#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "rocm_common/device_buffer.hpp"
#include "rocm_common/hip_util.hpp"

constexpr int WARMUP = 5;
constexpr int ITERS = 20;

inline const char* hipblasStatusString(hipblasStatus_t status) {
  switch (status) {
    case HIPBLAS_STATUS_SUCCESS:
      return "HIPBLAS_STATUS_SUCCESS";
    case HIPBLAS_STATUS_NOT_INITIALIZED:
      return "HIPBLAS_STATUS_NOT_INITIALIZED";
    case HIPBLAS_STATUS_ALLOC_FAILED:
      return "HIPBLAS_STATUS_ALLOC_FAILED";
    case HIPBLAS_STATUS_INVALID_VALUE:
      return "HIPBLAS_STATUS_INVALID_VALUE";
    case HIPBLAS_STATUS_MAPPING_ERROR:
      return "HIPBLAS_STATUS_MAPPING_ERROR";
    case HIPBLAS_STATUS_EXECUTION_FAILED:
      return "HIPBLAS_STATUS_EXECUTION_FAILED";
    case HIPBLAS_STATUS_INTERNAL_ERROR:
      return "HIPBLAS_STATUS_INTERNAL_ERROR";
    case HIPBLAS_STATUS_NOT_SUPPORTED:
      return "HIPBLAS_STATUS_NOT_SUPPORTED";
    case HIPBLAS_STATUS_ARCH_MISMATCH:
      return "HIPBLAS_STATUS_ARCH_MISMATCH";
    default:
      return "HIPBLAS_STATUS_UNKNOWN";
  }
}

inline Void hipblasCheck(
    hipblasStatus_t status,
    std::source_location loc = std::source_location::current()) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    return compat::unexpected(HipError{
        .code = hipErrorUnknown,
        .message = std::string(loc.file_name()) + ":" +
                   std::to_string(loc.line()) +
                   " — hipblas error: " + hipblasStatusString(status)});
  }
  return {};
}

// RAII wrapper
// hipblasDestroy runs on every return path
struct HipblasHandle {
  hipblasHandle_t h = nullptr;
  ~HipblasHandle() {
    if (h) hipblasDestroy(h);
  }
};

struct GemmShape {
  std::string label;
  int m, n, k;
};

std::vector<GemmShape> buildShapes() {
  std::vector<GemmShape> shapes;

  // Square
  for (int n : {256, 512, 1024, 2048, 4096}) {
    shapes.push_back({"square_" + std::to_string(n), n, n, n});
  }

  // Skinny: fixed M = N = 4096, small K sweeps low-to-moderate AI
  for (int k : {8, 16, 32, 64, 128, 256, 512}) {
    shapes.push_back({"skinny_k" + std::to_string(k), 4096, 4096, k});
  }

  return shapes;
}

// Row-major C(m x n) = A(m x k) * B(k x n) via hipBLAS's column-major API.
//
// row-major A, B, C => column-major A^T, B^T, C^T
// So C = A*B implies C^T = B^T*A^T
//
// Swapping the operand order and dimensions computes the row-major product
// without transposing any data
Void runGemm(hipblasHandle_t handle, const float* dA, const float* dB,
             float* dC, int m, int n, int k, const float* alpha,
             const float* beta) {
  TRY_VOID(hipblasCheck(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m,
                                     k, alpha, dB, n, dA, k, beta, dC, n)));
  return {};
}

// CPU reference for a single output element — used for a light sanity check
float cpuGemmElement(const std::vector<float>& A, const std::vector<float>& B,
                     int n, int k, int row, int col) {
  float sum = 0.0f;
  for (int l = 0; l < k; l++) {
    sum += A[static_cast<size_t>(row) * k + l] *
           B[static_cast<size_t>(l) * n + col];
  }
  return sum;
}

Void verifySample(const std::vector<float>& A, const std::vector<float>& B,
                  const std::vector<float>& C, int m, int n, int k) {
  struct Sample {
    int row, col;
  };
  const std::vector<Sample> samples = {{0, 0}, {m / 2, n / 2}, {m - 1, n - 1}};

  for (const auto& s : samples) {
    float expected = cpuGemmElement(A, B, n, k, s.row, s.col);
    float actual = C[static_cast<size_t>(s.row) * n + s.col];
    float tol = std::max(1e-3f, std::fabs(expected) * 1e-3f);

    if (std::fabs(actual - expected) > tol) {
      return compat::unexpected(HipError{
          .code = hipErrorUnknown,
          .message = "GEMM sanity check failed at (" + std::to_string(s.row) +
                     "," + std::to_string(s.col) + "): got " +
                     std::to_string(actual) + " expected " +
                     std::to_string(expected)});
    }
  }

  std::cerr << "GEMM sanity check passed (m=" << m << " n=" << n << " k=" << k
            << ")\n";
  return {};
}

Void run() {
  HipblasHandle handle;
  TRY_VOID(hipblasCheck(hipblasCreate(&handle.h)));

  const float alpha = 1.0f;
  const float beta = 0.0f;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::cout
      << "label,m,n,k,iters,avg_ms,gflops,analytical_bytes,analytical_ai\n";

  bool verified = false;

  for (const auto& shape : buildShapes()) {
    int m = shape.m, n = shape.n, k = shape.k;

    std::vector<float> h_A(static_cast<size_t>(m) * k);
    std::vector<float> h_B(static_cast<size_t>(k) * n);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

    TRY_VAL(d_A, DeviceBuffer<float>::alloc(static_cast<size_t>(m) * k));
    TRY_VAL(d_B, DeviceBuffer<float>::alloc(static_cast<size_t>(k) * n));
    TRY_VAL(d_C, DeviceBuffer<float>::alloc(static_cast<size_t>(m) * n));

    TRY_VOID(d_A.upload(h_A));
    TRY_VOID(d_B.upload(h_B));

    for (int i = 0; i < WARMUP; i++) {
      TRY_VOID(
          runGemm(handle.h, d_A.ptr, d_B.ptr, d_C.ptr, m, n, k, &alpha, &beta));
    }
    TRY_VOID(hipCheck(hipDeviceSynchronize()));

    hipEvent_t start, stop;
    TRY_VOID(hipCheck(hipEventCreate(&start)));
    TRY_VOID(hipCheck(hipEventCreate(&stop)));

    TRY_VOID(hipCheck(hipEventRecord(start)));
    for (int i = 0; i < ITERS; i++) {
      TRY_VOID(
          runGemm(handle.h, d_A.ptr, d_B.ptr, d_C.ptr, m, n, k, &alpha, &beta));
    }
    TRY_VOID(hipCheck(hipEventRecord(stop)));
    TRY_VOID(hipCheck(hipEventSynchronize(stop)));

    float elapsed_ms = 0.0f;
    TRY_VOID(hipCheck(hipEventElapsedTime(&elapsed_ms, start, stop)));
    TRY_VOID(hipCheck(hipEventDestroy(start)));
    TRY_VOID(hipCheck(hipEventDestroy(stop)));

    double avg_ms = static_cast<double>(elapsed_ms) / ITERS;
    double flops = 2.0 * m * n * k;
    double gflops = flops / (avg_ms / 1000.0) / 1e9;
    size_t analytical_bytes =
        (static_cast<size_t>(m) * k + static_cast<size_t>(k) * n +
         static_cast<size_t>(m) * n) *
        sizeof(float);
    double analytical_ai = flops / static_cast<double>(analytical_bytes);

    std::cout << shape.label << "," << m << "," << n << "," << k << "," << ITERS
              << "," << avg_ms << "," << gflops << "," << analytical_bytes
              << "," << analytical_ai << "\n";

    // Sanity-check only the first (smallest) shape
    if (!verified) {
      std::vector<float> h_C(static_cast<size_t>(m) * n);
      TRY_VOID(d_C.download(h_C));
      TRY_VOID(verifySample(h_A, h_B, h_C, m, n, k));
      verified = true;
    }
  }

  return {};
}

int main() {
  auto result = run();
  if (!result) {
    std::cerr << "Error: " << result.error().message << "\n";
    return 1;
  }
  return 0;
}
