/* demo-meta
{
  "id": "sm80.combination.matrix.stem_sparse_mask",
  "title": "Sparse mask with sink, window and diagonal",
  "stage": "sm80",
  "kind": "combination",
  "topic": "matrix",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A top-K threshold combines with fixed initial and recent-window positions and the absolute query diagonal."
  ],
  "prerequisites": [
    "sm80.combination.sorting.stem_radix_budget"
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

__global__ void stem_sparse_mask_kernel(const int* in, int diag, int* out) {
    int col = threadIdx.x;
    bool selected = in[col];
    // 将分数筛选位置与固定初始位置, 最近窗口和 query 对角线合并.
    selected |= col < 2;
    selected |= col <= diag && col > diag - 4;
    selected |= col == diag;
    out[col] = selected;
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 7 == 0;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    stem_sparse_mask_kernel<<<1, 32>>>(device_in, 18, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return int(i % 7 == 0 || i < 2 || (i >= 15 && i <= 18)); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
