/* demo-meta
{
  "id": "sm80.combination.scan.top_p_cutoff",
  "title": "Nucleus sampling prefix cutoff",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "After sorting probabilities descending, the minimal prefix reaching the requested probability mass is retained."
  ],
  "prerequisites": [
    "sm80.combination.scan.kogge_stone"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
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

__global__ void top_p_cutoff_kernel(const float* in, int* out) {
    int lane = threadIdx.x;
    float p = in[lane], s = p;
    for (int d = 1; d < 32; d *= 2) {
        float prior = __shfl_up_sync(0xffffffff, s, d);
        if (lane >= d) s += prior;
    }
    // 保留 exclusive 累积概率小于 p 的 token, 包括第一个使累计概率达到阈值的 token.
    float before = lane == 0 ? 0.f : s - p;
    out[lane] = before < .75f;
}
int main() {
    int host[32]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(32 - i) / 528.f;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    top_p_cutoff_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        int before = i * (65 - i) / 2;
        return before < 396 ? 1 : 0;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
