/* demo-meta
{
  "id": "sm80.cuda.runtime.memset",
  "title": "Byte initialization",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaMemset"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaMemset repeats one byte, not an integer value."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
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

int main() {
    unsigned* p = nullptr;
    unsigned value = 0;
    CUDA_CHECK(cudaMalloc(&p, sizeof(value)));
    // cudaMemset 对每个字节填充 0x12, 因此最终 32 位的值为 0x12121212.
    CUDA_CHECK(cudaMemset(p, 0x12, sizeof(value)));
    CUDA_CHECK(cudaMemcpy(&value, p, sizeof(value), cudaMemcpyDeviceToHost));
    verify::require(value == 0x12121212u);
    CUDA_CHECK(cudaFree(p));
}
