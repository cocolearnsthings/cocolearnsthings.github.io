#pragma once

/* BF16 square GEMM kernels with FP32 accumulation.
 * Modes: 0 = A @ B, 1 = A @ BF16(B + C), 2 = A @ B + A @ C.
 * Mirrors the CuTe partitioning in CUTLASS examples/cute/tutorial/hopper/wgmma_sm90.cu.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/bfloat16.h>

namespace cuda_fused_square {

using namespace cute;
using Element = cutlass::bfloat16_t;

template <int Mode, int BM, int BN, int BK, int Stages>
struct Tile {
  static constexpr int Threads = BM == 64 ? 128 : 256;
  using LayoutA = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Element>{},
                                        Shape<Int<BM>, Int<BK>, Int<Stages>>{}));
  using LayoutB = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<Element>{},
                                        Shape<Int<BN>, Int<BK>, Int<Stages>>{}, Step<_2, _1, _3>{}));
  struct Storage {
    // Swizzled operand bases must remain aligned. Put barriers after the data.
    alignas(1024) Element a[cosize_v<LayoutA>];
    alignas(128) Element b[cosize_v<LayoutB>];
    alignas(128) Element c[Mode != 0 ? cosize_v<LayoutB> : 1];
    uint64_t ready[Stages];
  };
};

template <int Mode, int BM, int BN, int BK, int Stages, int Pending, class TmaA, class TmaB>
__global__ __launch_bounds__(BM == 64 ? 128 : 256)
void fused_sum_kernel(Element const* a, Element const* b, Element const* c,
                      Element* out, int m, int n, int k,
                      __grid_constant__ TmaA const tma_a,
                      __grid_constant__ TmaB const tma_b,
                      __grid_constant__ TmaB const tma_c) {
  constexpr int Threads = Tile<Mode, BM, BN, BK, Stages>::Threads;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& smem = *reinterpret_cast<typename Tile<Mode, BM, BN, BK, Stages>::Storage*>(storage);
  auto sA = make_tensor(make_smem_ptr(smem.a), typename Tile<Mode, BM, BN, BK, Stages>::LayoutA{});
  auto sB = make_tensor(make_smem_ptr(smem.b), typename Tile<Mode, BM, BN, BK, Stages>::LayoutB{});
  auto sC = make_tensor(make_smem_ptr(smem.c), typename Tile<Mode, BM, BN, BK, Stages>::LayoutB{});
  auto copy_c = as_position_independent_swizzle_tensor(sC);
  auto copy_b = as_position_independent_swizzle_tensor(sB);
  auto mma = make_tiled_mma(
      GMMA::ss_op_selector<Element, Element, float, Shape<Int<BM>, Int<BN>, Int<BK>>,
                           GMMA::Major::K, GMMA::Major::MN>(),
      Layout<Shape<Int<Threads / 128>, _1, _1>>{});
  auto thread_mma = mma.get_slice(threadIdx.x);
  auto fragment_a = thread_mma.make_fragment_A(thread_mma.partition_A(sA));
  auto fragment_b = thread_mma.make_fragment_B(thread_mma.partition_B(sB));
  auto fragment_c = thread_mma.make_fragment_B(thread_mma.partition_B(sC));
  auto coordinates = thread_mma.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
  auto accumulator = thread_mma.make_fragment_C(coordinates);
  clear(accumulator);

  int tiles_m = (m + BM - 1) / BM;
  int tiles_n = (n + BN - 1) / BN;
  int group = blockIdx.x / (8 * tiles_n);
  int group_m = min(tiles_m - group * 8, 8);
  int within = blockIdx.x % (8 * tiles_n);
  int const row_start = (group * 8 + within % group_m) * BM;
  int const col_start = (within / group_m) * BN;
  auto gA = local_tile(tma_a.get_tma_tensor(make_shape(m, k)),
                       make_shape(Int<BM>{}, Int<BK>{}), make_coord(row_start / BM, _));
  auto gB = local_tile(tma_b.get_tma_tensor(make_shape(n, k)),
                       make_shape(Int<BN>{}, Int<BK>{}), make_coord(col_start / BN, _));
  auto gC = local_tile(tma_c.get_tma_tensor(make_shape(n, k)),
                       make_shape(Int<BN>{}, Int<BK>{}), make_coord(col_start / BN, _));
  auto pair_A = tma_partition(tma_a, Int<0>{}, Layout<_1>{},
                              group_modes<0, 2>(sA), group_modes<0, 2>(gA));
  auto tAgA = get<0>(pair_A);
  auto tAsA = get<1>(pair_A);
  auto pair_B = tma_partition(tma_b, Int<0>{}, Layout<_1>{},
                              group_modes<0, 2>(sB), group_modes<0, 2>(gB));
  auto tBgB = get<0>(pair_B);
  auto tBsB = get<1>(pair_B);
  auto pair_C = tma_partition(tma_c, Int<0>{}, Layout<_1>{},
                              group_modes<0, 2>(sC), group_modes<0, 2>(gC));
  auto tCgC = get<0>(pair_C);
  auto tCsC = get<1>(pair_C);
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  if (threadIdx.x == 0) {
    for (int i = 0; i < Stages; ++i) Barrier::init(&smem.ready[i], 1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  auto stage = [&](int tile, int slot) {
    if (threadIdx.x == 0) {
      Barrier::arrive_and_expect_tx(&smem.ready[slot], 2 * BK * (BM + BN * (1 + (Mode != 0))));
      copy(tma_a.with(smem.ready[slot]), tAgA(_, tile), tAsA(_, slot));
      copy(tma_b.with(smem.ready[slot]), tBgB(_, tile), tBsB(_, slot));
      if constexpr (Mode != 0) copy(tma_c.with(smem.ready[slot]), tCgC(_, tile), tCsC(_, slot));
    }
  };
  int const tiles = (k + BK - 1) / BK;
  for (int i = 0; i < min(tiles, Stages); ++i) stage(i, i);
  if constexpr (Pending != 0) {
    // Only WGMMA instructions can access the accumulator while a batch is pending.
    warpgroup_fence_operand(accumulator);
    warpgroup_arrive();
  }
  for (int tile = 0; tile < tiles; ++tile) {
    int slot = tile % Stages;
    Barrier::wait(&smem.ready[slot], (tile / Stages) % 2);
    __syncthreads();
    if constexpr (Mode == 1) {
      CUTE_UNROLL
      for (int chunk = 0; chunk < BN * BK / (Threads * 8); ++chunk) {
        unsigned i = (threadIdx.x + chunk * Threads) * 8;
        unsigned row = i / BN, col = i % BN;
        uint4 values = *reinterpret_cast<uint4*>(&copy_b(col, row, slot));
        uint4 extra = *reinterpret_cast<uint4*>(&copy_c(col, row, slot));
        auto add = [](unsigned lhs, unsigned rhs) {
          unsigned sum;
          asm("add.bf16x2 %0, %1, %2;" : "=r"(sum) : "r"(lhs), "r"(rhs));
          return sum;
        };
        values = {add(values.x, extra.x), add(values.y, extra.y),
                  add(values.z, extra.z), add(values.w, extra.w)};
        *reinterpret_cast<uint4*>(&copy_b(col, row, slot)) = values;
      }
      cutlass::arch::fence_view_async_shared();
      __syncthreads();
    }
    if constexpr (Pending == 0) {
      warpgroup_fence_operand(accumulator);
      warpgroup_arrive();
    }
    cute::gemm(mma, fragment_a(_, _, _, slot), fragment_b(_, _, _, slot), accumulator);
    if constexpr (Mode == 2) {
      cute::gemm(mma, fragment_a(_, _, _, slot), fragment_c(_, _, _, slot), accumulator);
    }
    warpgroup_commit_batch();
    warpgroup_wait<Pending>();
    if constexpr (Pending == 0) warpgroup_fence_operand(accumulator);
    __syncthreads();
    if constexpr (Pending == 0) {
      if (tile + Stages < tiles) stage(tile + Stages, slot);
    } else {
      // The completed batch used the previous slot. Both warp groups must release it.
      if (tile > 0 && tile + Stages - 1 < tiles) stage(tile + Stages - 1, (tile - 1) % Stages);
    }
  }

  if constexpr (Pending != 0) {
    warpgroup_wait<0>();
    warpgroup_fence_operand(accumulator);
  }
  CUTE_UNROLL
  for (int i = 0; i < size(accumulator); ++i) {
    int row = row_start + get<0>(coordinates(i));
    int col = col_start + get<1>(coordinates(i));
    out[int64_t(row) * n + col] = Element(accumulator(i));
  }
}

template <int Mode, int BM, int BN, int BK, int Stages, int Pending>
void launch(torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& c,
            torch::Tensor& out, cudaStream_t stream) {
  static_assert(Mode >= 0 && Mode <= 2);
  static_assert(Pending == 0 || Pending == 1);
  static_assert(Stages > Pending);
  int m = a.size(0), k = a.size(1), n = b.size(1);
  TORCH_CHECK(m % BM == 0 && n % BN == 0 && k % BK == 0,
              "square TMA kernel requires complete tiles; got M=", m,
              ", N=", n, ", K=", k, "; tile=", BM, "x", BN, "x", BK);
  int64_t blocks = int64_t(m / BM) * (n / BN);
  TORCH_CHECK(blocks <= 2147483647,
              "square TMA grid exceeds 2147483647 blocks; got ", blocks);
  auto a_ptr = reinterpret_cast<Element const*>(a.data_ptr());
  auto b_ptr = reinterpret_cast<Element const*>(b.data_ptr());
  auto c_ptr = reinterpret_cast<Element const*>(c.data_ptr());
  auto sa = typename Tile<Mode, BM, BN, BK, Stages>::LayoutA{};
  auto sb = typename Tile<Mode, BM, BN, BK, Stages>::LayoutB{};
  auto tma_a = make_tma_atom(
      SM90_TMA_LOAD{}, make_tensor(a_ptr, make_shape(m, k), make_stride(k, Int<1>{})),
      sa(_, _, 0), make_shape(Int<BM>{}, Int<BK>{}));
  auto tma_b = make_tma_atom(
      SM90_TMA_LOAD{}, make_tensor(b_ptr, make_shape(n, k), make_stride(Int<1>{}, n)),
      sb(_, _, 0), make_shape(Int<BN>{}, Int<BK>{}));
  auto tma_c = make_tma_atom(
      SM90_TMA_LOAD{}, make_tensor(c_ptr, make_shape(n, k), make_stride(Int<1>{}, n)),
      sb(_, _, 0), make_shape(Int<BN>{}, Int<BK>{}));
  auto kernel = fused_sum_kernel<Mode, BM, BN, BK, Stages, Pending, decltype(tma_a), decltype(tma_b)>;
  constexpr int Threads = Tile<Mode, BM, BN, BK, Stages>::Threads;
  int bytes = sizeof(typename Tile<Mode, BM, BN, BK, Stages>::Storage);
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  kernel<<<dim3(blocks), Threads, bytes, stream>>>(
      a_ptr, b_ptr, c_ptr, reinterpret_cast<Element*>(out.data_ptr()), m, n, k, tma_a, tma_b, tma_c);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cuda_fused_square
