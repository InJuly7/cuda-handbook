/* demo-meta
{
  "id": "sm80.combination.algorithms.expert_group_lookup",
  "title": "Locate an expert by cumulative row offsets",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Upper-bound lookup handles empty experts and maps compact row indices into padded group storage."
  ],
  "prerequisites": [
    "sm80.combination.scan.expert_prefix_offsets"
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

__global__ void expert_group_lookup_kernel(const int* prefix, const int* padded, int* out) {
    int r = threadIdx.x;
    if (r < 17) {
        int left = 0, right = 4;
        // 查找最后一个 prefix <= r 的位置, 跳过偏移量相同的空 expert.
        while (left + 1 < right) {
            int m = (left + right) / 2;
            if (prefix[m] <= r)
                left = m;
            else
                right = m;
        }
        // 将 expert 内部行偏移映射到带 padding 的布局.
        out[r] = padded[left] + r - prefix[left];
    }
}
int main() {
    int host[17]{}, *device = nullptr;
    int host_prefix[5] = {0, 3, 3, 8, 17};
    int* device_prefix = nullptr;
    CUDA_CHECK(cudaMalloc(&device_prefix, sizeof(host_prefix)));
    CUDA_CHECK(cudaMemcpy(device_prefix, host_prefix, sizeof(host_prefix), cudaMemcpyHostToDevice));
    int host_padded[4] = {0, 4, 4, 12};
    int* device_padded = nullptr;
    CUDA_CHECK(cudaMalloc(&device_padded, sizeof(host_padded)));
    CUDA_CHECK(cudaMemcpy(device_padded, host_padded, sizeof(host_padded), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    expert_group_lookup_kernel<<<1, 32>>>(device_prefix, device_padded, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 3 ? i : (i < 8 ? i + 1 : i + 4); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_prefix));
    CUDA_CHECK(cudaFree(device_padded));
}
