/* demo-meta
{
  "id": "sm80.combination.algorithms.cooperative_expert_route",
  "title": "Cooperative count and route",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [
    "cudaLaunchAttributeCooperative"
  ],
  "knowledge_points": [
    "CTAs publish shared expert histograms, grid-sync, and emit unique grouped positions in one cooperative kernel."
  ],
  "prerequisites": [
    "sm80.cuda.synchronization.cooperative_grid",
    "sm80.combination.algorithms.expert_row_route"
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

#include <cooperative_groups.h>
__global__ void cooperative_expert_route_kernel(const int* experts, int* counts, int* cursor, int* output) {
    __shared__ int local[4];
    int lane = threadIdx.x, idx = blockIdx.x * blockDim.x + lane;
    if (lane < 4) local[lane] = 0;
    __syncthreads();
    atomicAdd(&local[experts[idx]], 1);
    __syncthreads();
    if (lane < 4) atomicAdd(&counts[lane], local[lane]);
    // 所有 CTA 完成 expert 计数后, 才能计算全局 expert 区间.
    cooperative_groups::this_grid().sync();
    int e = experts[idx], base = 0;
    for (int j = 0; j < e; ++j) base += counts[j];
    // 在所属 expert 的连续区间内申请一个唯一位置.
    int slot = atomicAdd(&cursor[e], 1);
    output[base + slot] = idx;
}
int main() {
    int *counts = nullptr, *cursor = nullptr, *out = nullptr, host[64]{};
    int host_experts[64];
    for (int i = 0; i < 64; ++i) host_experts[i] = (i * 3) % 4;
    int* device_experts = nullptr;
    CUDA_CHECK(cudaMalloc(&device_experts, sizeof(host_experts)));
    CUDA_CHECK(cudaMemcpy(device_experts, host_experts, sizeof(host_experts), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&counts, 4 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&cursor, 4 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(host)));
    CUDA_CHECK(cudaMemset(counts, 0, 4 * sizeof(int)));
    CUDA_CHECK(cudaMemset(cursor, 0, 4 * sizeof(int)));
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeCooperative;
    attribute.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(2);
    config.blockDim = dim3(32);
    config.attrs = &attribute;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, cooperative_expert_route_kernel, device_experts, counts, cursor, out));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(64, [&](int i) { return host[i] >= 0 && host[i] < 64 && (host[i] * 3) % 4 == i / 16; });
    int seen[64]{};
    for (int v : host) ++seen[v];
    verify::all_equal(seen, 1);
    CUDA_CHECK(cudaFree(counts));
    CUDA_CHECK(cudaFree(cursor));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(device_experts));
}
