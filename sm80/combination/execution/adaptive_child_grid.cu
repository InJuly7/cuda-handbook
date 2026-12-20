/* demo-meta
{
  "id": "sm80.combination.execution.adaptive_child_grid",
  "title": "Adaptive child grid sizes",
  "stage": "sm80",
  "kind": "combination",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Parent threads select different sample counts from device data and launch independent child grids for disjoint output segments."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_fire_forget",
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    481,
    489
  ],
  "rdc": true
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

__global__ void adaptive_child_grid_sample_kernel(float* out, int slot, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    float x = float(t) / (count - 1);
    out[slot * 64 + t] = (1 - x) * (1 - x) + 2 * (1 - x) * x * float(slot) + x * x * 4;
}
__global__ void adaptive_child_grid_parent_kernel(const int* counts, float* out) {
    int slot = threadIdx.x;
    if (slot < 3) {
        // 根据 device 数据确定子 grid 大小, 每个 child 写入独立的输出区间.
        int n = counts[slot];
        adaptive_child_grid_sample_kernel<<<(n + 31) / 32, 32, 0, cudaStreamFireAndForget>>>(out, slot, n);
    }
}
int main() {
    int counts[3] = {5, 13, 43}, *n = nullptr;
    float host[192], *p = nullptr;
    for (float& x : host) x = -99;
    CUDA_CHECK(cudaMalloc(&n, sizeof(counts)));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMemcpy(n, counts, sizeof(counts), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p, host, sizeof(host), cudaMemcpyHostToDevice));
    adaptive_child_grid_parent_kernel<<<1, 32>>>(n, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(3, 64, [&](int s, int i) {
        if (i >= counts[s]) return host[s * 64 + i] == -99;
        float x = float(i) / (counts[s] - 1);
        float ref = (1 - x) * (1 - x) + 2 * (1 - x) * x * s + x * x * 4;
        return fabsf(host[s * 64 + i] - ref) < 1e-5f;
    });
    CUDA_CHECK(cudaFree(n));
    CUDA_CHECK(cudaFree(p));
}
