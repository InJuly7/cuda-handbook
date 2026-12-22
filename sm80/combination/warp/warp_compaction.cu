/* demo-meta
{
  "id": "sm80.combination.warp.warp_compaction",
  "title": "Warp predicate compaction",
  "stage": "sm80",
  "kind": "combination",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Ballot plus population count produces a unique compacted index for every selected lane, a building block for partitioning points."
  ],
  "prerequisites": [
    "sm80.cuda.warp.ballot_sync",
    "sm80.cuda.numeric.popc",
    "sm80.combination.sorting.radix_partition"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    492,
    495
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

__global__ void warp_compaction_kernel(const int* in, int* out) {
    unsigned t = threadIdx.x;
    bool keep = in[t] > 0;
    // __ballot_sync(0xffffffff, keep) 让 32 个 lane 投票, 返回相同的 32 bit mask.
    // mask 的 bit t 为 1 表示 Tt 的 keep=true, bit 0 对应 T0.
    // 本例前 10 个 lane 的输入和投票 (其余 lane 继续按相同规律排列):
    // lane:   T0 T1 T2 T3 T4 T5 T6 T7 T8 T9
    // in[t]:  -2 -1  0  1  2 -2 -1  0  1  2
    // keep:    0  0  0  1  1  0  0  0  1  1
    // mask 的最低 10 bit 从高位到低位写为 0b1100011000.
    unsigned mask = __ballot_sync(0xffffffff, keep);
    // (1u << t) - 1 生成低 t 位全是 1 的掩码,
    // mask & 掩码只保留 T0..T(t-1) 的投票.
    // __popc 统计这些 1 bit 的数量, 即当前元素前面有多少个正数, 也就是输出下标.
    // 例如 T8: 0xff & mask = 0x18 (T3,T4), __popc(0x18)=2, 因此写 out[2]=1.
    // 入选 lane: T3 T4 T8 T9 ... -> 输出下标: 0 1 2 3 ... , 保持原始顺序.
    if (keep) out[__popc(mask & ((1u << t) - 1))] = in[t];
    // __popc(mask) 是 32 个 lane 中正数的总数 (12), out[32] 专门保存这个长度.
    if (t == 0) out[32] = __popc(mask);
}
int main() {
    int source[32]{}, result[33]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 32; ++i) source[i] = i % 5 - 2;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    warp_compaction_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int expected[32], count = 0;
    for (int x : source)
        if (x > 0) expected[count++] = x;
    verify::equal(result, expected, count);
    verify::require(result[32] == count);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
