/* demo-meta
{
  "id": "sm80.ptx.numeric.rsqrt_approx",
  "title": "rsqrt.approx.ftz.f32",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "rsqrt.approx.ftz.f32"
  ],
  "variants": [],
  "knowledge_points": [
    "The approximate FTZ instruction agrees with a host reference on normal floating-point inputs."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define RSQRT_APPROX_FTZ(dst, src) asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(dst) : "f"(src))
__global__ void rsqrt_approx_kernel(float* out) {
    float x = float(1 << (2 * (threadIdx.x % 5)));
    float result;
    // 通过一条 PTX 指令计算近似的平方根倒数.
    RSQRT_APPROX_FTZ(result, x);
    out[threadIdx.x] = result;
}
int main() {
    float host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    rsqrt_approx_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return std::abs(host[i] - (1.0f / (1 << (i % 5)))) < 1e-5f; });

    CUDA_CHECK(cudaFree(device));
}
