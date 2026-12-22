/* demo-meta
{
  "id": "sm80.cuda.sorting.cub_radix_sort",
  "title": "CUB block radix sort key-value",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cub::BlockRadixSort",
    "BlockRadixSort::SortDescending"
  ],
  "variants": [],
  "knowledge_points": [
    "BlockRadixSort sorts floating-point logits descending and preserves the associated token ids across two items per lane."
  ],
  "prerequisites": [
    "sm80.combination.sorting.radix_sort"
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
#include <cub/block/block_radix_sort.cuh>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void cub_radix_sort_kernel(int* out) {
    // 在 block 范围内对每个 lane 的两个 key 排序, 同时保留对应的 token ID.
    using Sort = cub::BlockRadixSort<float, 32, 2, int>;
    __shared__ typename Sort::TempStorage scratch;
    int i = threadIdx.x;
    float keys[2] = {float((2 * i * 17) % 64), float(((2 * i + 1) * 17) % 64)};
    int ids[2] = {2 * i, 2 * i + 1};
    // BlockRadixSort<KeyT,BLOCK_DIM_X,ITEMS_PER_THREAD,ValueT> 以 blocked 布局接收 key/value.
    // SortDescending 原地降序排列 keys 并同步移动 ids, 输出仍为 blocked (T0 持有前两个元素).
    Sort(scratch).SortDescending(keys, ids);
    out[2 * i] = ids[0];
    out[2 * i + 1] = ids[1];
}
int main() {
    int host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cub_radix_sort_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(64, [&](int i) { return host[i] >= 0 && host[i] < 64 && (host[i] * 17) % 64 == 63 - i; });

    CUDA_CHECK(cudaFree(device));
}
