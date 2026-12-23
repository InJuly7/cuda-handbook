/* demo-meta
{
  "id": "sm80.cuda.sorting.cub_radix_sort",
  "title": "CUB block radix sort key-value",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "sorting",
  "target": "sm_80",
  "learned": true,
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

__global__ void cub_radix_sort_kernel(const float* in, int* out) {
    // BlockRadixSort<KeyT, BLOCK_DIM_X, ITEMS_PER_THREAD, ValueT> 的参数为 float, 32, 2, int.
    // block 内 32 个线程各持有 2 个 float key 和 2 个关联的 int ID, 合计 64 组 key/ID.
    using Sort = cub::BlockRadixSort<float, 32, 2, int>;
    __shared__ typename Sort::TempStorage scratch;
    int i = threadIdx.x;
    float keys[2] = {in[2 * i], in[2 * i + 1]};
    int ids[2] = {2 * i, 2 * i + 1};
    // blocked 布局: 每个 lane 持有连续两个元素, T0 持有 ID 0,1, T1 持有 ID 2,3, 依此类推.
    // 排序前 (key,ID):
    // T0: (0,0)   (17,1)    T1: (34,2)  (51,3)    T2: (4,4)   (21,5)
    // SortDescending 以 key 为排序条件, 降序排列全部 64 组, ID 始终随对应的 key 一起移动.
    // 排序后仍为 blocked 布局, 每个 lane 的两组记录在排序结果中相邻:
    // T0: (63,15) (62,30)   T1: (61,45) (60,60)   T2: (59,11) (58,26)
    Sort(scratch).SortDescending(keys, ids);
    // 只将排序后的 ID 写到 out, 前 6 项是 [15,30,45,60,11,26], host 可用 key = (ID * 17) % 64 验证降序.
    out[2 * i] = ids[0];
    out[2 * i + 1] = ids[1];
}
int main() {
    int host[64]{}, *device = nullptr;
    float host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = float((i * 17) % 64);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cub_radix_sort_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(64, [&](int i) { return host[i] >= 0 && host[i] < 64 && (host[i] * 17) % 64 == 63 - i; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
