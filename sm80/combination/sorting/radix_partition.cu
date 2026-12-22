/* demo-meta
{
  "id": "sm80.combination.sorting.radix_partition",
  "title": "Stable radix bit partition",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Ballot and popcount compute a stable destination rank within zero and one buckets, without atomics."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync",
    "sm80.cuda.numeric.popc",
    "sm80.combination.scan.scan_exclusive"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    308,
    311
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

__global__ void radix_partition_kernel(const int* in, int* out) {
    unsigned t = threadIdx.x;
    bool bit = in[t] & 1;
    // ballot 返回 32 位 lane 谓词掩码; bit == 1, 当前线程t, 对应位置1
    // before 只保留编号小于当前 lane 的位.
    unsigned ones = __ballot_sync(0xffffffff, bit), before = (1u << t) - 1;
    // __popc(mask) 统计置位数, 可据此计算每个 bucket 内的 exclusive rank.
    unsigned zeros_before = __popc(~ones & before);
    unsigned ones_before = __popc(ones & before);
    unsigned total_ones = __popc(ones);
    unsigned total_zeros = 32 - __popc(ones);
    // 先放置 bit 为 0 的元素, 再放置 bit 为 1 的元素, 两组内部保持原 lane 顺序.
    // 如果 bit 为 0, 统计自己之前有多少个 0.
    // 如果 bit 为 1, 统计全部 0 的数量, 再加上自己之前 1 的数量.
    unsigned rank = bit ? total_zeros + ones_before : zeros_before;
    out[rank] = t;

    // 以实际输入的 T0~T7 为例, 仅展示掩码的低 8 位 (最右侧对应 T0).
    // 以 T6 (bit=1) 为例:
    // ones              = 11000011
    // ~ones             = 00111100
    // before = (1<<6)-1 = 00111111
    // ~ones & before    = 00111100 -> zeros_before = 4 (T2~T5)
    //  ones & before    = 00000011 -> ones_before  = 2 (T0~T1)
    // 8 位示例中 total_ones=4, total_zeros=4, T6 的 rank=4+2=6.
    // 实际 32 位掩码中 total_ones=16, total_zeros=16, 因此 out[18]=6.
}
int main() {
    int source[32]{}, result[32]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = (i * 17 + 11) % 23;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    radix_partition_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int index[32];
    for (int i = 0; i < 32; ++i) index[i] = i;
    std::stable_sort(index, index + 32, [&](int a, int b) { return (source[a] & 1) < (source[b] & 1); });
    verify::equal(result, index);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
