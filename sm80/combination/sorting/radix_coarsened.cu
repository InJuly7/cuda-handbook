/* demo-meta
{
  "id": "sm80.combination.sorting.radix_coarsened",
  "title": "Two records per lane in radix sort",
  "stage": "sm80",
  "kind": "combination",
  "topic": "sorting",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Warp prefix scans count two local records per lane for every digit, keeping the sort stable while each lane processes multiple keys."
  ],
  "prerequisites": [
    "sm80.combination.sorting.radix_sort",
    "sm80.combination.scan.scan_coarsened"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    314,
    318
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

__global__ void radix_coarsened_kernel(const int* in, int* out) {
    __shared__ int index[64];
    unsigned t = threadIdx.x, position[2] = {2 * t, 2 * t + 1};
    for (int shift = 0; shift < 6; shift += 2) {
        unsigned d0 = (in[position[0]] >> shift) & 3, d1 = (in[position[1]] >> shift) & 3;
        int ranks[2] = {0, 0}, base = 0;
        for (unsigned digit = 0; digit < 4; ++digit) {
            // 扫描每个 lane 中匹配 digit 的记录数, exclusive 前缀和加本地排名保证每轮排序稳定.
            int count = (d0 == digit) + (d1 == digit), prefix = count;
            for (int delta = 1; delta < 32; delta *= 2) {
                int prev = __shfl_up_sync(0xffffffff, prefix, delta);
                if (t >= delta) prefix += prev;
            }
            if (d0 == digit) ranks[0] = base + prefix - count;
            if (d1 == digit) ranks[1] = base + prefix - count + (d0 == digit);
            base += __shfl_sync(0xffffffff, prefix, 31);
        }
        index[ranks[0]] = position[0];
        index[ranks[1]] = position[1];
        __syncwarp();
        position[0] = index[2 * t];
        position[1] = index[2 * t + 1];
        __syncwarp();
    }
    out[2 * t] = position[0];
    out[2 * t + 1] = position[1];
}
int main() {
    int source[64]{}, result[64]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 64; ++i) source[i] = (i * 17 + 11) % 31;
    CUDA_CHECK(cudaMalloc(&input, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&output, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(output, 0, sizeof(result)));
    radix_coarsened_kernel<<<1, 32>>>(input, output);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    int index[64];
    for (int i = 0; i < 64; ++i) index[i] = i;
    std::stable_sort(index, index + 64, [&](int a, int b) { return source[a] < source[b]; });
    verify::equal(result, index);
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
}
