/* demo-meta
{
  "id": "sm80.combination.sorting.merge_local_topk",
  "title": "Merge independent local top-K lists",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Keeping K candidates from each partition is sufficient for exact global top-K with a common tie rule."
  ],
  "prerequisites": [
    "sm80.combination.sorting.warp_bitonic_topk"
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

__global__ void merge_local_topk_kernel(int* out) {
    __shared__ int top[8];
    int lane = threadIdx.x;
    int part = lane / 16, l = lane % 16;
    int key = (lane * 9) % 31, rank = 0;
    for (int j = 0; j < 16; ++j) rank += (((16 * part + j) * 9) % 31 > key || (((16 * part + j) * 9) % 31 == key && j < l));
    // 使用相同的排名和 tie 规则时, 全局 top-4 必然来自各分区自身的 top-4.
    if (rank < 4) top[4 * part + rank] = lane;
    __syncwarp();
    if (lane < 8) {
        int index = top[lane], r = 0;
        for (int j = 0; j < 8; ++j) {
            int other = top[j];
            r += ((other * 9) % 31 > (index * 9) % 31 || ((other * 9) % 31 == (index * 9) % 31 && other < index));
        }
        if (r < 4) out[r] = index;
    }
}
int main() {
    int host[4]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    merge_local_topk_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(4, [&](int r) {
        int p = host[r], rank = 0;
        for (int j = 0; j < 32; ++j) rank += ((j * 9) % 31 > (p * 9) % 31 || ((j * 9) % 31 == (p * 9) % 31 && j < p));
        return rank == r;
    });

    CUDA_CHECK(cudaFree(device));
}
