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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__constant__ float tile[8];
__global__ void accumulate(float* out, int count) {
    int i = threadIdx.x;
    float sum = 0;
    for (int j = 0; j < count; ++j)
        sum += tile[j] * float(i + 1);
    out[i] += sum;
}
int main() {
    float source[19], result[32], *out = nullptr;
    for (int i = 0; i < 19; ++i)
        source[i] = float(i % 5 - 2);
    check(cudaMalloc(&out, sizeof(result)));
    check(cudaMemset(out, 0, sizeof(result)));
    for (int base = 0; base < 19; base += 8) {
        int count = (19 - base < 8) ? 19 - base : 8;
        check(cudaMemcpyToSymbol(tile, source + base, count * sizeof(float)));
        accumulate<<<1, 32>>>(out, count);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
    }
    check(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
    float sum = 0;
    for (float x : source)
        sum += x;
    for (int i = 0; i < 32; ++i)
        assert(result[i] == sum * (i + 1));
    check(cudaFree(out));
}
