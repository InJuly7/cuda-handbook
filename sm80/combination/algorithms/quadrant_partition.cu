/* demo-meta
{
  "id": "sm80.combination.algorithms.quadrant_partition",
  "title": "Four-way spatial partition",
  "stage": "sm80",
  "kind": "combination",
  "topic": "algorithms",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A block counts points in four quadrants, scans counts into offsets, then atomically scatters points into disjoint contiguous child ranges."
  ],
  "prerequisites": [
    "sm80.combination.histogram.histogram_private",
    "sm80.combination.scan.scan_exclusive",
    "sm80.cuda.numeric.float2_vector",
    "sm80.combination.algorithms.scatter_gather"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    491,
    495,
    501,
    502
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

__device__ int quadrant(float2 p) { return (p.x >= 0 ? 1 : 0) + (p.y >= 0 ? 2 : 0); }
__global__ void quadrant_partition_kernel(const float2* in, float2* out, int* boundaries) {
    __shared__ int count[4], cursor[4];
    int t = threadIdx.x;
    if (t < 4) count[t] = 0;
    __syncthreads();
    if (t < 19) atomicAdd(count + quadrant(in[t]), 1);
    __syncthreads();
    // 对四个象限的计数求 exclusive 前缀和, 得到连续子区间的起始位置.
    if (t == 0) {
        int sum = 0;
        for (int q = 0; q < 4; ++q) {
            boundaries[q] = sum;
            cursor[q] = sum;
            sum += count[q];
        }
        boundaries[4] = sum;
    }
    __syncthreads();
    // 将每个点写入所属象限内的唯一位置.
    if (t < 19) out[atomicAdd(cursor + quadrant(in[t]), 1)] = in[t];
}
int main() {
    float2 input[19], host[19], *a = nullptr, *b = nullptr;
    int offsets[5], *bounds = nullptr;
    for (int i = 0; i < 19; ++i) input[i] = make_float2(float(i - 9), float((i * 7) % 19 - 9));
    CUDA_CHECK(cudaMalloc(&a, sizeof(input)));
    CUDA_CHECK(cudaMalloc(&b, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&bounds, sizeof(offsets)));
    CUDA_CHECK(cudaMemcpy(a, input, sizeof(input), cudaMemcpyHostToDevice));
    quadrant_partition_kernel<<<1, 32>>>(a, b, bounds);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, b, sizeof(host), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(offsets, bounds, sizeof(offsets), cudaMemcpyDeviceToHost));
    verify::require(offsets[0] == 0 && offsets[4] == 19);
    verify::check_indices(4, [&](int q) { return offsets[q] <= offsets[q + 1]; });
    bool seen[19]{};
    verify::check_indices(19, [&](int j) {
        int q = 0;
        while (j >= offsets[q + 1]) ++q;
        int id = int(host[j].x) + 9;
        if (id < 0 || id >= 19 || seen[id]) return false;
        seen[id] = true;
        return host[j].y == input[id].y && (host[j].x >= 0 ? 1 : 0) + (host[j].y >= 0 ? 2 : 0) == q;
    });
    verify::all_equal(seen, true);
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(bounds));
}
