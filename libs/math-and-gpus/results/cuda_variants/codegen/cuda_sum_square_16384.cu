/* CUDA C++ kernels for sum, two products, and plain GEMM with BF16 inputs and FP32 accumulation.
 * Mirrors the CuTe partitioning in CUTLASS examples/cute/tutorial/hopper/wgmma_sm90.cu.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/bfloat16.h>
#include "skinny.cuh"
#include "square.cuh"

namespace cuda_fused {

using namespace cute;
using Element = cutlass::bfloat16_t;

template <int Mode, int BM, int BN>
struct Tile {
  using LayoutA = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Element>{},
                                        Shape<Int<BM>, _64, _2>{}));
  using LayoutB = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<Element>{},
                                        Shape<Int<BN>, _64, _2>{}));
  struct Storage {
    alignas(128) Element a[cosize_v<LayoutA>];
    alignas(128) Element b[cosize_v<LayoutB>];
    alignas(128) Element c[Mode == 2 ? cosize_v<LayoutB> : 1];
  };
};

template <int Mode, int BM, int BN>
__global__ __launch_bounds__(128)
void fused_sum_kernel(Element const* a, Element const* b, Element const* c,
                      Element* out, int m, int n, int k) {
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& smem = *reinterpret_cast<typename Tile<Mode, BM, BN>::Storage*>(storage);
  auto sA = make_tensor(make_smem_ptr(smem.a), typename Tile<Mode, BM, BN>::LayoutA{});
  auto sB = make_tensor(make_smem_ptr(smem.b), typename Tile<Mode, BM, BN>::LayoutB{});
  auto sC = make_tensor(make_smem_ptr(smem.c), typename Tile<Mode, BM, BN>::LayoutB{});
  auto copy_c = as_position_independent_swizzle_tensor(sC);
  auto copy_a = as_position_independent_swizzle_tensor(sA);
  auto copy_b = as_position_independent_swizzle_tensor(sB);
  auto mma = make_tiled_mma(SM90_64x64x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::MN>{});
  auto thread_mma = mma.get_slice(threadIdx.x);
  auto fragment_a = thread_mma.make_fragment_A(thread_mma.partition_A(sA));
  auto fragment_b = thread_mma.make_fragment_B(thread_mma.partition_B(sB));
  auto fragment_c = thread_mma.make_fragment_B(thread_mma.partition_B(sC));
  auto coordinates = thread_mma.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
  auto accumulator = thread_mma.make_fragment_C(coordinates);
  clear(accumulator);

  int const row_start = blockIdx.x * BM;
  int const col_start = blockIdx.y * BN;
  auto stage = [&](int tile, int slot) {
    CUTE_UNROLL
    for (int chunk = 0; chunk < BM * 64 / (128 * 8); ++chunk) {
      unsigned i = (threadIdx.x + chunk * 128) * 8;
      unsigned row = i / 64;
      unsigned col = i % 64;
      int global_k = tile * 64 + col;
      uint4 values{};
      if (row_start + row < m && global_k < k) {
        values = *reinterpret_cast<uint4 const*>(a + int64_t(row_start + row) * k + global_k);
      }
      *reinterpret_cast<uint4*>(&copy_a(row, col, slot)) = values;
    }
    CUTE_UNROLL
    for (int chunk = 0; chunk < BN * 64 / (128 * 8); ++chunk) {
      unsigned i = (threadIdx.x + chunk * 128) * 8;
      unsigned row = i / BN;
      unsigned col = i % BN;
      int global_k = tile * 64 + row;
      uint4 values{};
      uint4 extra{};
      if (global_k < k && col_start + col < n) {
        int64_t offset = int64_t(global_k) * n + col_start + col;
        values = *reinterpret_cast<uint4 const*>(b + offset);
        if constexpr (Mode != 0) {
          extra = *reinterpret_cast<uint4 const*>(c + offset);
        }
        if constexpr (Mode == 1) {
          auto add = [](unsigned lhs, unsigned rhs) {
            unsigned sum;
            asm("add.bf16x2 %0, %1, %2;" : "=r"(sum) : "r"(lhs), "r"(rhs));
            return sum;
          };
          values = {add(values.x, extra.x), add(values.y, extra.y),
                    add(values.z, extra.z), add(values.w, extra.w)};
        }
      }
      *reinterpret_cast<uint4*>(&copy_b(col, row, slot)) = values;
      if constexpr (Mode == 2) {
        *reinterpret_cast<uint4*>(&copy_c(col, row, slot)) = extra;
      }
    }
    // WGMMA reads through the async proxy. Each writer must publish its shared-memory stores.
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
  };

  stage(0, 0);
  int const tiles = (k + 63) / 64;
  for (int tile = 0; tile < tiles; ++tile) {
    int slot = tile % 2;
    warpgroup_fence_operand(accumulator);
    warpgroup_arrive();
    cute::gemm(mma, fragment_a(_, _, _, slot), fragment_b(_, _, _, slot), accumulator);
    if constexpr (Mode == 2) {
      cute::gemm(mma, fragment_a(_, _, _, slot), fragment_c(_, _, _, slot), accumulator);
    }
    warpgroup_commit_batch();

    // The other buffer is free. Its loads and addition can overlap the current WGMMA batch.
    if (tile + 1 < tiles) {
      stage(tile + 1, 1 - slot);
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accumulator);
    // All readers must finish before any thread reuses this batch's shared-memory buffer.
    __syncthreads();
  }

  CUTE_UNROLL
  for (int i = 0; i < size(accumulator); ++i) {
    int row = row_start + get<0>(coordinates(i));
    int col = col_start + get<1>(coordinates(i));
    if (row < m && col < n) {
      out[int64_t(row) * n + col] = Element(accumulator(i));
    }
  }
}

template <int Mode, int BM, int BN>
void launch(torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& c,
            torch::Tensor& out, cudaStream_t stream) {
  int m = a.size(0), k = a.size(1), n = b.size(1);
  fused_sum_kernel<Mode, BM, BN><<<dim3((m + BM - 1) / BM, (n + BN - 1) / BN), 128,
                                      sizeof(typename Tile<Mode, BM, BN>::Storage), stream>>>(
      reinterpret_cast<Element const*>(a.data_ptr()),
      reinterpret_cast<Element const*>(b.data_ptr()),
      Mode != 0 ? reinterpret_cast<Element const*>(c.data_ptr()) : nullptr,
      reinterpret_cast<Element*>(out.data_ptr()), m, n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int Mode>
void dispatch(torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& c,
              torch::Tensor& out, int config, cudaStream_t stream) {
  if (config == 8) {
    return cuda_fused_square::launch<Mode, 128, 128, 64, 2, 0>(a, b, c, out, stream);
  }
  if (config == 9) {
    return cuda_fused_square::launch<Mode, 256, 128, 64, 3, 1>(a, b, c, out, stream);
  }
  if (config == 10) {
    return cuda_fused_square::launch<Mode, 64, 64, 128, 2, 0>(a, b, c, out, stream);
  }
  if (config >= 4 && config < 8) {
    return cuda_fused_skinny::launch<Mode>(
        reinterpret_cast<__nv_bfloat16 const*>(a.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(b.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(c.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        a.size(0), b.size(1), a.size(1), config - 4, stream);
  }
  switch (config) {
    case 0: return launch<Mode, 64, 64>(a, b, c, out, stream);
    case 1: return launch<Mode, 64, 128>(a, b, c, out, stream);
    case 2: return launch<Mode, 128, 64>(a, b, c, out, stream);
    case 3: return launch<Mode, 128, 128>(a, b, c, out, stream);
    default: TORCH_CHECK(false, "unknown config ", config, "; supported: 0, 1, 2, 3");
  }
}

template <int Mode, int BM, int BN>
void configure_kernel() {
  C10_CUDA_CHECK(cudaFuncSetAttribute(fused_sum_kernel<Mode, BM, BN>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     sizeof(typename Tile<Mode, BM, BN>::Storage)));
}

void require_hopper(int device) {
  auto const* props = at::cuda::getDeviceProperties(device);
  TORCH_CHECK(props->major == 9 && props->minor == 0,
              "cuda_fused needs an sm90 GPU; device ", device, " has capability ",
              props->major, ".", props->minor);
}

void configure(int device) {
  c10::cuda::CUDAGuard guard(device);
  require_hopper(device);
  cuda_fused_skinny::configure();
  configure_kernel<0, 64, 64>();
  configure_kernel<0, 64, 128>();
  configure_kernel<0, 128, 64>();
  configure_kernel<0, 128, 128>();
  configure_kernel<1, 64, 64>();
  configure_kernel<1, 64, 128>();
  configure_kernel<1, 128, 64>();
  configure_kernel<1, 128, 128>();
  configure_kernel<2, 64, 64>();
  configure_kernel<2, 64, 128>();
  configure_kernel<2, 128, 64>();
  configure_kernel<2, 128, 128>();
}

torch::Tensor matmul(torch::Tensor a, torch::Tensor b, std::optional<torch::Tensor> c, int config, int mode) {
  TORCH_CHECK(config >= 0 && config < 11, "unknown config ", config, "; supported: 0 through 10");
  TORCH_CHECK(mode >= 0 && mode <= 2, "unknown mode ", mode, "; supported: 0=single, 1=sum, 2=two");
  TORCH_CHECK((mode == 0) == !c.has_value(), "mode ", mode, " needs C to be ", mode == 0 ? "None" : "a tensor");
  auto check = [&](torch::Tensor const& t, char const* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA; got ", t.device());
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be BF16; got ", t.scalar_type());
    TORCH_CHECK(t.dim() == 2, name, " must have 2 dimensions; got ", t.sizes());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous; got strides ", t.strides());
    TORCH_CHECK(t.device() == a.device(), name, " is on ", t.device(), "; expected ", a.device());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                name, " must have a 16-byte aligned pointer; got ", t.data_ptr());
    TORCH_CHECK(!t.requires_grad(), name, " requires gradients; cuda_fused supports forward execution only");
    TORCH_CHECK(t.size(0) > 0 && t.size(1) > 0 && t.size(0) < (1 << 30) && t.size(1) < (1 << 30),
                name, " dimensions must be in [1, 2^30); got ", t.sizes());
  };
  check(a, "A");
  check(b, "B");
  TORCH_CHECK(config < 4 || config >= 8 || a.size(0) <= 16,
              "skinny CUDA configs require M <= 16; got ", a.size(0));
  if (config >= 8) {
    int bm = config == 8 ? 128 : config == 9 ? 256 : 64;
    int bn = config == 10 ? 64 : 128;
    int bk = config == 10 ? 128 : 64;
    TORCH_CHECK(config != 10 || (a.size(0) <= 1024 && b.size(1) <= 1024),
                "small square TMA config requires M,N <= 1024; got M=", a.size(0), ", N=", b.size(1));
    TORCH_CHECK(a.size(0) % bm == 0 && b.size(1) % bn == 0 && a.size(1) % bk == 0,
                "square TMA config ", config, " requires complete tiles; got M=", a.size(0),
                ", N=", b.size(1), ", K=", a.size(1), "; tile=", bm, "x", bn, "x", bk);
    TORCH_CHECK((a.size(0) / bm) * (b.size(1) / bn) <= 2147483647,
                "square TMA grid exceeds 2147483647 blocks; got M=", a.size(0), ", N=", b.size(1));
  }
  TORCH_CHECK(a.size(1) == b.size(0), "A and B dimensions do not match: ", a.sizes(), " and ", b.sizes());
  TORCH_CHECK(a.size(1) % 8 == 0 && b.size(1) % 8 == 0,
              "K and N must be multiples of 8; got K=", a.size(1), ", N=", b.size(1));
  TORCH_CHECK(b.size(1) <= 64 * 65535, "N exceeds the launch limit ", 64 * 65535, "; got ", b.size(1));
  if (c) {
    check(*c, "C");
    TORCH_CHECK(c->sizes() == b.sizes(), "C shape ", c->sizes(), " must equal B shape ", b.sizes());
  }
  c10::cuda::CUDAGuard guard(a.device());
  require_hopper(a.get_device());
  auto out = torch::empty({a.size(0), b.size(1)}, a.options());
  auto stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  if (mode == 0) {
    dispatch<0>(a, b, b, out, config, stream);
  } else if (mode == 1) {
    dispatch<1>(a, b, *c, out, config, stream);
  } else {
    dispatch<2>(a, b, *c, out, config, stream);
  }
  return out;
}

}  // namespace cuda_fused

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("configure", &cuda_fused::configure);
  module.def("matmul", &cuda_fused::matmul);
}
