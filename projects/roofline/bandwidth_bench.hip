#include <hip/hip_runtime.h>

#include <cmath>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "rocm_common/device_buffer.hpp"
#include "rocm_common/hip_util.hpp"

// Results reflect real HBM bandwidth
// because ~256M elements per buffer (~1GiB), which is well past L2
constexpr size_t N = 1ull << 28;
constexpr int THREADS = 256;
constexpr int WARMUP = 5;
constexpr int ITERS = 20;

__global__ void copyKernel(const float* in, float* out, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];
}

__global__ void triadKernel(const float* in1, const float* in2, float* out,
                            float scalar, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in1[i] + scalar * in2[i];
}

// Runs `launch` WARMUP+ITERS times, timing only the ITERS region with hipEvent.
// Shared by runCopy/runTriad since the alloc/verify specifics differ but the
// timing harness doesn't.
Result<double> timeLaunches(const std::function<void()>& launch) {
  for (int i = 0; i < WARMUP; i++) launch();
  TRY_VOID(hipCheck(hipGetLastError()));
  TRY_VOID(hipCheck(hipDeviceSynchronize()));

  hipEvent_t start, stop;
  TRY_VOID(hipCheck(hipEventCreate(&start)));
  TRY_VOID(hipCheck(hipEventCreate(&stop)));

  TRY_VOID(hipCheck(hipEventRecord(start)));
  for (int i = 0; i < ITERS; i++) launch();
  TRY_VOID(hipCheck(hipEventRecord(stop)));
  TRY_VOID(hipCheck(hipEventSynchronize(stop)));

  float elapsed_ms = 0.0f;
  TRY_VOID(hipCheck(hipEventElapsedTime(&elapsed_ms, start, stop)));
  TRY_VOID(hipCheck(hipEventDestroy(start)));
  TRY_VOID(hipCheck(hipEventDestroy(stop)));

  return static_cast<double>(elapsed_ms) / ITERS;
}

Void runCopy() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_in(N);
  for (auto& v : h_in) v = dist(rng);

  TRY_VAL(d_in, DeviceBuffer<float>::alloc(N));
  TRY_VAL(d_out, DeviceBuffer<float>::alloc(N));
  TRY_VOID(d_in.upload(h_in));

  dim3 threads(THREADS);
  dim3 blocks(static_cast<unsigned int>((N + THREADS - 1) / THREADS));

  TRY_VAL(avg_ms, timeLaunches([&]() {
            hipLaunchKernelGGL(copyKernel, blocks, threads, 0, 0, d_in.ptr,
                               d_out.ptr, N);
          }));

  size_t bytes_moved = 2 * N * sizeof(float);  // read + write
  double achieved_gbps =
      static_cast<double>(bytes_moved) / (avg_ms / 1000.0) / 1e9;

  std::cout << "copy," << bytes_moved << "," << avg_ms << "," << achieved_gbps
            << "\n";

  // Sanity check on a few sampled elements — copy is bit-exact, no tolerance
  // needed.
  std::vector<float> h_out(N);
  TRY_VOID(d_out.download(h_out));
  for (size_t idx : {static_cast<size_t>(0), N / 2, N - 1}) {
    if (h_out[idx] != h_in[idx]) {
      return compat::unexpected(HipError{
          .code = hipErrorUnknown,
          .message =
              "copy sanity check failed at index " + std::to_string(idx)});
    }
  }
  std::cerr << "✓ copy sanity check passed\n";

  return {};
}

Void runTriad() {
  std::mt19937 rng(43);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_in1(N), h_in2(N);
  for (auto& v : h_in1) v = dist(rng);
  for (auto& v : h_in2) v = dist(rng);

  constexpr float scalar = 2.5f;

  TRY_VAL(d_in1, DeviceBuffer<float>::alloc(N));
  TRY_VAL(d_in2, DeviceBuffer<float>::alloc(N));
  TRY_VAL(d_out, DeviceBuffer<float>::alloc(N));
  TRY_VOID(d_in1.upload(h_in1));
  TRY_VOID(d_in2.upload(h_in2));

  dim3 threads(THREADS);
  dim3 blocks(static_cast<unsigned int>((N + THREADS - 1) / THREADS));

  TRY_VAL(avg_ms, timeLaunches([&]() {
            hipLaunchKernelGGL(triadKernel, blocks, threads, 0, 0, d_in1.ptr,
                               d_in2.ptr, d_out.ptr, scalar, N);
          }));

  size_t bytes_moved =
      3 * N * sizeof(float);  // read in1 + read in2 + write out
  double achieved_gbps =
      static_cast<double>(bytes_moved) / (avg_ms / 1000.0) / 1e9;

  std::cout << "triad," << bytes_moved << "," << avg_ms << "," << achieved_gbps
            << "\n";

  std::vector<float> h_out(N);
  TRY_VOID(d_out.download(h_out));
  for (size_t idx : {static_cast<size_t>(0), N / 2, N - 1}) {
    float expected = h_in1[idx] + scalar * h_in2[idx];
    if (std::fabs(h_out[idx] - expected) > 1e-4f) {
      return compat::unexpected(HipError{
          .code = hipErrorUnknown,
          .message =
              "triad sanity check failed at index " + std::to_string(idx)});
    }
  }
  std::cerr << "✓ triad sanity check passed\n";

  return {};
}

int main() {
  std::cout << "label,bytes_moved,avg_ms,achieved_gbps\n";

  if (auto r = runCopy(); !r) {
    std::cerr << "Error: " << r.error().message << "\n";
    return 1;
  }
  if (auto r = runTriad(); !r) {
    std::cerr << "Error: " << r.error().message << "\n";
    return 1;
  }
  return 0;
}
