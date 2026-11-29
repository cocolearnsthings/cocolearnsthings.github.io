// PyTorch binding for the CUTLASS sm90 gated GEMM, configured to compute out = A @ B + A @ C.
//
// Mirrors cutlass/examples/113_hopper_gemm_activation_fusion/113_hopper_gemm_fused_gated_act.cu
// (TMA + wgmma, warp-specialized pingpong). The example computes x0 * act(x1). The copy of
// sm90_visitor_gated_act.hpp in this folder computes x0 + x1 instead (with act = Identity).
//
// The kernel computes the transposed problem out^T = [B^T ; C^T] @ A^T. The gated operand
// [B^T ; C^T] is one 2n x k row-major tensor. Each 16-row group of an M tile holds 8 columns of B
// and the same 8 columns of C, so each A tile is read once for both products. The epilogue adds
// the two fp32 accumulators and rounds once to bf16.
//
// The gated operand must be K-major. With an M-major (k x 2n) operand, the gated M mode is only
// 8 elements contiguous, the TMA box is 16 bytes wide and the kernel is about 2x slower.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "gated_stride.hpp"
#include "gated_builder.hpp"

namespace {

using namespace cute;

using Element = cutlass::bfloat16_t;
constexpr int kAlignment = 128 / cutlass::sizeof_bits<Element>::value;

// Names follow the kernel's transposed problem: kernel A = [B^T ; C^T] (2n x k, K-major),
// kernel B = torch A (m x k, K-major), kernel D = out^T (n x m, M-major).
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::ColumnMajor;

using ProblemShape = Shape<int, int, int, int>;
using GatedProblemShape = decltype(cutlass::sm90_make_gated_shape<0>(ProblemShape{}));

using TileShape = Shape<_128, _128, _64>;
using ClusterShape = Shape<_2, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::Sm90CollectiveBuilderGated<
    cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, float,
    /*ElementIntermediate=*/float,
    Element, LayoutD, kAlignment,
    Element, LayoutD, kAlignment,
    cutlass::epilogue::TmaWarpSpecialized,
    cutlass::epilogue::thread::Identity,
    /*Quantize=*/false>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::Sm90CollectiveBuilderGated<
    cutlass::arch::OpClassTensorOp,
    Element, LayoutA, kAlignment,
    Element, LayoutB, kAlignment,
    float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<GatedProblemShape, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = GemmKernel::StrideA;
using StrideB = GemmKernel::StrideB;
using StrideC = GemmKernel::StrideC;
using StrideD = GemmKernel::CollectiveEpilogue::FusionCallbacks::Operation::GmemLayoutTagAux;

}  // namespace

// Shapes, dtypes and contiguity are validated in the Python wrapper.
torch::Tensor hopper_interleaved_add(torch::Tensor a, torch::Tensor bc) {
  c10::cuda::CUDAGuard guard(a.device());
  int const m = a.size(0), k = a.size(1), n = bc.size(0) / 2;
  auto out = torch::empty({m, n}, a.options());

  auto stride_a = cutlass::sm90_make_gated_packed_stride(StrideA{}, {2 * n, k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(StrideB{}, {m, k, 1});
  auto stride_c = cutlass::sm90_make_gated_packed_stride(StrideC{}, {2 * n, m, 1});
  auto stride_d = cutlass::sm90_make_gated_packed_stride(StrideD{}, {n, m, 1});

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = a.get_device();
  hw_info.sm_count = at::cuda::getDeviceProperties(a.get_device())->multiProcessorCount;

  typename Gemm::Arguments args;
  decltype(args.epilogue.thread) fusion_args{};
  fusion_args.alpha = 1.0f;
  fusion_args.beta = 0.0f;
  fusion_args.ptr_D = reinterpret_cast<Element*>(out.data_ptr());
  fusion_args.dD = stride_d;

  args = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      cutlass::sm90_make_gated_shape<0>(make_shape(2 * n, m, k, 1)),
      {reinterpret_cast<Element const*>(bc.data_ptr()), stride_a,
       reinterpret_cast<Element const*>(a.data_ptr()), stride_b},
      {fusion_args, nullptr, stride_c, nullptr, {}},
      hw_info,
  };

  Gemm gemm;
  cutlass::Status status = gemm.can_implement(args);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS sm90 gated GEMM cannot run (m, k, n) = (", m, ", ", k, ", ", n,
              "): ", cutlassGetStatusString(status));
  auto workspace = torch::empty({static_cast<int64_t>(Gemm::get_workspace_size(args))},
                                a.options().dtype(torch::kUInt8));
  auto stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  status = gemm.initialize(args, workspace.data_ptr(), stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS sm90 gated GEMM initialize failed: ", cutlassGetStatusString(status));
  status = gemm.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS sm90 gated GEMM launch failed: ", cutlassGetStatusString(status), " (",
              cudaGetErrorString(cudaGetLastError()), ")");
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hopper_interleaved_add", &hopper_interleaved_add,
        "out = a @ b + a @ c with the CUTLASS sm90 gated GEMM; bc = torch.cat([b, c], dim=1).t().contiguous() (bf16)");
}
