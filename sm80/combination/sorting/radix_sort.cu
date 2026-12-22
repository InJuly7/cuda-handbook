/* demo-meta
{
  "id": "sm80.combination.sorting.radix_sort",
  "title": "Stable two-bit radix sort",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each two-bit pass uses four stable bucket ballots and a shared-memory reorder; the final index order sorts all key bits."
  ],
  "prerequisites": [
    "sm80.combination.sorting.radix_partition",
    "sm80.cuda.synchronization.syncwarp"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    312,
    317
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void radix_sort_kernel(const int* in, int* out) {
    __shared__ int positions[32];
    unsigned t = threadIdx.x, key = in[t], original = t;
    unsigned before = (1u << t) - 1;
    // LSD radix sort 每轮处理低到高的 2 bit, 4 个 bucket, 00 01 10 11;
    // 稳定分区保留前一轮已排好的低位顺序.
    for (int shift = 0; shift < 6; shift += 2) {
        unsigned bits = (key >> shift) & 3, rank = 0;
        // 将上一课的 0/1 两组扩展为 00/01/10/11 四组, 分别统计组总数和组内前缀偏移.
        for (unsigned bucket = 0; bucket < 4; ++bucket) {
            // 所有元素对于当前 bucket 的投票结果
            unsigned bucket_mask = __ballot_sync(0xffffffff, bits == bucket);
            // 统计所有元素进入到当前 bucket 的个数
            unsigned total_in_bucket = __popc(bucket_mask);
            // 当前元素之前所有元素的投票结果中进入到当前 bucket 的个数
            unsigned bucket_before = __popc(bucket_mask & before);
            if (bucket < bits)
                rank += total_in_bucket;
            else if (bucket == bits)
                rank += bucket_before;
        }
        // rank 是新位置, original 是输入元素的原始索引; scatter 后下一轮按新 lane 顺序处理.
        positions[rank] = original;
        __syncwarp();
        // 按新顺序重新读取 key;
        // __syncwarp() 保证本轮读取完成再复用 positions.
        original = positions[t];
        key = in[original];
        __syncwarp();
    }
    out[t] = original;
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = (i * 17 + 11) % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    radix_sort_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int index[32];
    for (int i = 0; i < 32; ++i) index[i] = i;
    std::stable_sort(index, index + 32, [&](int a, int b) { return source[a] < source[b]; });
    verify::equal(result, index);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
