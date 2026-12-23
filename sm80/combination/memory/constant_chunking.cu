/* demo-meta
{
  "id": "sm80.combination.memory.constant_chunking",
  "title": "Chunked constant-memory staging",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "The host repeatedly loads a bounded constant tile; each subsequent kernel adds its contribution to persistent output."
  ],
  "prerequisites": [
    "sm80.cuda.memory.constant_memory",
    "sm80.combination.algorithms.loop_fission"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    415,
    418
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

__constant__ float tile[8];
__global__ void constant_chunking_kernel(const float* in, float* out, int count) {
    int i = threadIdx.x;
    float sum = 0;
    for (int j = 0; j < count; ++j) sum += tile[j] * in[i];
    // 将每次加载的 constant memory chunk 的贡献累加到已有输出.
    out[i] += sum;
}
int main() {
    float source[19], result[32], *out = nullptr;
    for (int i = 0; i < 19; ++i) source[i] = float(i % 5 - 2);
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&out, sizeof(result)));
    CUDA_CHECK(cudaMemset(out, 0, sizeof(result)));
    for (int base = 0; base < 19; base += 8) {
        int count = (19 - base < 8) ? 19 - base : 8;
        CUDA_CHECK(cudaMemcpyToSymbol(tile, source + base, count * sizeof(float)));
        constant_chunking_kernel<<<1, 32>>>(device_in, out, count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
    float sum = 0;
    for (float x : source) sum += x;
    verify::generated(result, [&](int i) { return sum * (i + 1); });
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(device_in));
}
