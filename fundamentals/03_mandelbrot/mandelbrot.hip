// mandelbrot.hip
#include <hip/hip_runtime.h>
#include <fstream>
#include <vector>
#include "rocm_common/hip_util.hpp"
#include "rocm_common/device_buffer.hpp"

constexpr int THREADS = 16;
constexpr int WIDTH = 1920;
constexpr int HEIGHT = 1080;
constexpr int MAX_ITER = 256;
constexpr int OUT = WIDTH * HEIGHT;

__global__ void mandelbrot(unsigned char* out, int width, int height, int maxIter) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (width <= px || height <= py) return;

    float x0 = (px / static_cast<float>(width)) * 3.5f - 2.5f;
    float y0 = (py / static_cast<float>(height)) * 2.0f - 1.0f;
    float x = 0, y = 0;
    int i = 0;

    while (x * x + y * y <= 4.0f && i < maxIter) {
        float xx = x * x - y * y + x0;
        y = 2 * x * y + y0;
        x = xx;
        i++;
    }

    out[py * width + px] = static_cast<unsigned char>(i * 255 / maxIter);
}

Void run() {
    TRY_VAL(buf_out, DeviceBuffer<unsigned char>::alloc(OUT));

    dim3 threads(THREADS, THREADS);
    dim3 blocks((WIDTH + THREADS - 1) / THREADS, (HEIGHT + THREADS - 1) / THREADS);
    hipLaunchKernelGGL(mandelbrot, blocks, threads, 0, 0,
                       buf_out.ptr, WIDTH, HEIGHT, MAX_ITER);

    TRY_VOID(hipCheck(hipGetLastError()));
    TRY_VOID(hipCheck(hipDeviceSynchronize()));

    // Download result
    std::vector<unsigned char> buf_result(OUT);
    TRY_VOID(buf_out.download(buf_result));

    // write PGM image
    std::ofstream result("mandelbrot.pgm");
    if (!result) {
        return compat::unexpected(HipError{
            .code    = hipErrorUnknown,
            .message = "Failed to open output file"
        });
    }

    result << "P5\n" << WIDTH << " " << HEIGHT << "\n255\n";
    result.write(reinterpret_cast<char*>(buf_result.data()), OUT);
    if (!result) {
        return compat::unexpected(HipError{
            .code    = hipErrorUnknown,
            .message = "Failed to write output file"
        });
    }

    std::cout << "Mandelbrot image saved to mandelbrot.pgm\n";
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
