/* demo-meta
{
  "id": "sm80.combination.warp.warp_divergence",
  "title": "Divergent and converged warp branches",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Lanes may take distinct control paths; reconvergence permits a subsequent full-warp collective."
  ],
  "prerequisites": [
    "sm80.cuda.warp.shfl_sync",
    "sm80.cuda.synchronization.syncwarp"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    102,
    105
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void warp_divergence_kernel(const int* in, int* out) {
    int t = threadIdx.x;
    // SIMT warp 内 lane 可以依据各自条件选择不同路径; 同一 warp 内的分歧可能降低执行效率.
    // 这里偶数 lane 和奇数 lane 分别取不同表达式, 随后在共同路径上执行 collective.
    int value = t % 2 == 0 ? in[t] + 10 : in[t] - 10;
    // 各 lane 计算完分支对应的值后, 再共同执行完整 warp 的 shuffle.
    // 所有 lane 都读取 T1 的 value, 也就是 -9.
    out[t] = __shfl_sync(0xffffffff, value, 1) + value;
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    warp_divergence_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return (i % 2 == 0 ? i + 1 : i - 19); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
