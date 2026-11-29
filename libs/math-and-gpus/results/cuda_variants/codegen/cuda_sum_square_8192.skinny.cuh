/* BF16 GEMM kernels for M <= 16. Modes are single, sum, and two products.
 * Mirrors the WMMA fragment operations in CUDA's crt/mma.h.
 */

#pragma once

#include <cuda_bf16.h>
#include <mma.h>

namespace cuda_fused_skinny {
using E = __nv_bfloat16;
namespace wmma = nvcuda::wmma;

template <int Mode, int BN, int BK, int Stages = 3, int Threads = (BN < 64 ? BN * 2 : 128)>
__global__ __launch_bounds__(Threads)
void kernel(E const* a, E const* b, E const* c, E* out, int m, int n, int k) {
  extern __shared__ __align__(32) unsigned char smem[];
  E* sa = reinterpret_cast<E*>(smem);
  E* sb = sa + Stages * 16 * (BK + 8);
  E* sc = sb + Stages * BK * (BN + 8);
  float* tmp = reinterpret_cast<float*>(sc + (Mode != 0 ? Stages * BK * (BN + 8) : 0));
  int warp = threadIdx.x / 32;
  int end = (k + BK - 1) / BK;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[(BN + 63) / 64];
  for (int t = 0; t < (BN + 63) / 64; ++t) {
    wmma::fill_fragment(acc[t], 0.f);
  }

  auto load = [&](int tile, int slot) {
    #pragma unroll
    for (int chunk = 0; chunk < 16 * BK / (Threads * 8); ++chunk) {
      int i = (threadIdx.x + chunk * Threads) * 8;
      int row = i / BK, col = i % BK;
      int valid = (row < m && tile * BK + col < k && tile < end) ? 16 : 0;
      unsigned dst = __cvta_generic_to_shared(sa + slot * 16 * (BK + 8) + row * (BK + 8) + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(a + int64_t(row) * k + tile * BK + col), "r"(valid) : "memory");
    }
    #pragma unroll
    for (int chunk = 0; chunk < BK * BN / (Threads * 8); ++chunk) {
      int i = (threadIdx.x + chunk * Threads) * 8;
      int row = i / BN, col = i % BN;
      int valid = (tile * BK + row < k && blockIdx.x * BN + col < n && tile < end) ? 16 : 0;
      int64_t idx = int64_t(tile * BK + row) * n + blockIdx.x * BN + col;
      unsigned dst = __cvta_generic_to_shared(sb + slot * BK * (BN + 8) + row * (BN + 8) + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(b + idx), "r"(valid) : "memory");
      if constexpr (Mode != 0) {
        dst = __cvta_generic_to_shared(sc + slot * BK * (BN + 8) + row * (BN + 8) + col);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(c + idx), "r"(valid) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  #pragma unroll
  for (int st = 0; st < Stages; ++st) {
    load(st, st);
  }
  for (int tile = 0; tile < end; ++tile) {
    int slot = tile % Stages;
    asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1) : "memory");
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, E, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, sa + slot * 16 * (BK + 8) + kk, BK + 8);
      #pragma unroll
      for (int t = 0; t < (BN + 63) / 64; ++t) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::row_major> fb;
        wmma::load_matrix_sync(fb, sb + slot * BK * (BN + 8) + kk * (BN + 8) + warp * 16 + t * 64, BN + 8);
        if constexpr (Mode == 1) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::row_major> fc;
          wmma::load_matrix_sync(fc, sc + slot * BK * (BN + 8) + kk * (BN + 8) + warp * 16 + t * 64, BN + 8);
          // B and C must use the same fragment layout so each pair contains matching elements.
          static_assert(decltype(fb)::num_elements % 2 == 0);
          #pragma unroll
          for (int x = 0; x < fb.num_elements; x += 2) {
            unsigned lhs = *reinterpret_cast<unsigned*>(&fb.x[x]);
            unsigned rhs = *reinterpret_cast<unsigned*>(&fc.x[x]);
            asm("add.bf16x2 %0,%0,%1;" : "+r"(lhs) : "r"(rhs));
            *reinterpret_cast<unsigned*>(&fb.x[x]) = lhs;
          }
        }
        wmma::mma_sync(acc[t], fa, fb, acc[t]);
        if constexpr (Mode == 2) {
          wmma::load_matrix_sync(fb, sc + slot * BK * (BN + 8) + kk * (BN + 8) + warp * 16 + t * 64, BN + 8);
          wmma::mma_sync(acc[t], fa, fb, acc[t]);
        }
      }
    }
    // Every warp must finish its shared-memory reads before the slot is reused.
    __syncthreads();
    load(tile + Stages, slot);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  #pragma unroll
  for (int t = 0; t < (BN + 63) / 64; ++t) {
    wmma::store_matrix_sync(tmp + warp * 16 + t * 64, acc[t], BN + 8, wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * BN; i += Threads) {
    int row = i / BN, col = i % BN;
    if (row < m && blockIdx.x * BN + col < n) {
      out[int64_t(row) * n + blockIdx.x * BN + col] = __float2bfloat16(tmp[row * (BN + 8) + col]);
    }
  }
}

template <int Mode, int BN, int BK>
constexpr int shared_bytes() {
  return (3 * 16 * (BK + 8) + 3 * BK * (BN + 8) * (Mode == 0 ? 1 : 2)) * 2
         + 16 * (BN + 8) * 4;
}

template <int Mode, int BN, int BK>
void configure_kernel() {
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel<Mode, BN, BK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<Mode, BN, BK>()));
}

template <int Mode>
void configure_mode() {
  configure_kernel<Mode, 32, 64>();
  configure_kernel<Mode, 32, 128>();
  configure_kernel<Mode, 64, 128>();
  configure_kernel<Mode, 128, 64>();
}

inline void configure() {
  configure_mode<0>();
  configure_mode<1>();
  configure_mode<2>();
}

template <int Mode, int BN, int BK>
void launch_tile(E const* a, E const* b, E const* c, E* out,
                 int m, int n, int k, cudaStream_t stream) {
  constexpr int threads = BN < 64 ? BN * 2 : 128;
  kernel<Mode, BN, BK><<<(n + BN - 1) / BN, threads, shared_bytes<Mode, BN, BK>(), stream>>>(
      a, b, c, out, m, n, k);
}

template <int Mode>
void launch(E const* a, E const* b, E const* c, E* out,
            int m, int n, int k, int config, cudaStream_t stream) {
  TORCH_CHECK(m <= 16, "skinny CUDA configs require M <= 16; got ", m);
  switch (config) {
    case 0: launch_tile<Mode, 32, 64>(a, b, c, out, m, n, k, stream); break;
    case 1: launch_tile<Mode, 32, 128>(a, b, c, out, m, n, k, stream); break;
    case 2: launch_tile<Mode, 64, 128>(a, b, c, out, m, n, k, stream); break;
    case 3: launch_tile<Mode, 128, 64>(a, b, c, out, m, n, k, stream); break;
    default: TORCH_CHECK(false, "unknown skinny config ", config, "; supported: 0, 1, 2, 3");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace cuda_fused_skinny
