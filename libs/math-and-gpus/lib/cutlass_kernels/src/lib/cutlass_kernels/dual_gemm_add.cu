// PyTorch binding for the CUTLASS DualGemm kernel, configured to compute out = A @ B + A @ C.
//
// Mirrors cutlass/examples/45_dual_gemm/dual_gemm.cu. The kernel loads each A tile once into
// shared memory and feeds it to two tensor-core MMAs, one against B and one against C, with two
// fp32 accumulators. The epilogue rounds each accumulator to bf16 and then adds the two in fp32.
// DualGemm is an sm80 kernel (cp.async + mma.sync). It runs on sm90 but does not use TMA or wgmma.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/linear_combination.h"

#include "device/dual_gemm.h"

namespace {

using Element = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ElementCompute = float;
constexpr int kAlignment = 128 / cutlass::sizeof_bits<Element>::value;

// D2 = D0 + D1, computed in fp32 and rounded once to bf16.
struct AddCombine {
  struct Params {};
  CUTLASS_HOST_DEVICE AddCombine(Params) {}
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  template <int kCount>
  CUTLASS_HOST_DEVICE cutlass::Array<Element, kCount> operator()(
      cutlass::Array<Element, kCount> const& lhs, cutlass::Array<Element, kCount> const& rhs) const {
    cutlass::NumericArrayConverter<float, Element, kCount> to_float;
    cutlass::NumericArrayConverter<Element, float, kCount> to_bf16;
    cutlass::plus<cutlass::Array<float, kCount>> add;
    return to_bf16(add(to_float(lhs), to_float(rhs)));
  }
};

using AccumulatorOnly = cutlass::epilogue::thread::LinearCombination<
    Element, kAlignment, ElementAccumulator, ElementCompute,
    cutlass::epilogue::thread::ScaleType::Nothing>;

template <int TbM, int TbN, int TbK, int WarpM, int WarpN, int WarpK, int Stages>
using DualGemmAdd = cutlass::gemm::device::DualGemm<
    Element, cutlass::layout::RowMajor,                                // A: m x k
    Element, cutlass::layout::RowMajor, cutlass::layout::RowMajor,     // B, C: k x n
    Element, cutlass::layout::RowMajor,                                // out: m x n
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TbM, TbN, TbK>,
    cutlass::gemm::GemmShape<WarpM, WarpN, WarpK>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    AccumulatorOnly, AccumulatorOnly, AddCombine,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    Stages,
    /*StoreD0=*/false, /*StoreD1=*/false, /*SplitKSerial=*/false>;

// Each warp holds two accumulators, so the warp tile is kept at 64x32 to stay under 255 registers.
using Tile128x128x32 = DualGemmAdd<128, 128, 32, 64, 32, 32, 4>;
using Tile128x64x64 = DualGemmAdd<128, 64, 64, 64, 32, 64, 3>;

template <typename Gemm>
void run(torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& c, torch::Tensor& out) {
  int const m = a.size(0), k = a.size(1), n = b.size(1);
  auto ptr = [](torch::Tensor const& t) { return reinterpret_cast<Element*>(t.data_ptr()); };
  cutlass::TensorRef<Element, cutlass::layout::RowMajor> no_tensor{nullptr, cutlass::layout::RowMajor(0)};

  typename Gemm::Arguments args{
      cutlass::gemm::DualGemmMode::kGemm,
      {m, n, k},
      {ptr(a), cutlass::layout::RowMajor(k)},
      {ptr(b), cutlass::layout::RowMajor(n)},
      no_tensor,
      no_tensor,
      {ptr(c), cutlass::layout::RowMajor(n)},
      no_tensor,
      no_tensor,
      {ptr(out), cutlass::layout::RowMajor(n)},
  };

  Gemm gemm;
  cutlass::Status status = Gemm::can_implement(args);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS DualGemm cannot run (m, k, n) = (", m, ", ", k, ", ", n,
              "): ", cutlassGetStatusString(status));
  auto stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
  status = gemm.initialize(args, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS DualGemm initialize failed: ", cutlassGetStatusString(status));
  status = gemm.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS DualGemm launch failed: ", cutlassGetStatusString(status), " (",
              cudaGetErrorString(cudaGetLastError()), ")");
}

}  // namespace

// Shapes, dtypes and contiguity are validated in the Python wrapper.
torch::Tensor dual_gemm_add(torch::Tensor a, torch::Tensor b, torch::Tensor c, std::string const& tile) {
  c10::cuda::CUDAGuard guard(a.device());
  auto out = torch::empty({a.size(0), b.size(1)}, a.options());
  if (tile == "128x128x32") {
    run<Tile128x128x32>(a, b, c, out);
  } else if (tile == "128x64x64") {
    run<Tile128x64x64>(a, b, c, out);
  } else {
    TORCH_CHECK(false, "unknown tile '", tile, "'; supported: 128x128x32, 128x64x64");
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dual_gemm_add", &dual_gemm_add, "out = a @ b + a @ c with CUTLASS DualGemm (bf16)");
}
