/* demo-meta
{
  "id": "sm80.cuda.memory.alignment",
  "title": "CUDA data alignment",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__align__"
  ],
  "variants": [],
  "knowledge_points": [
    "Explicit alignment ensures a vector-sized structure has the expected size and alignment."
  ],
  "prerequisites": [
    "sm80.cuda.memory.shared_memory"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

// 要求 Vec 的地址按照 16 字节对齐, 对应四个 32 位分量.
struct __align__(16) Vec {
    float x, y, z, w;
};
static_assert(sizeof(Vec) == 16);
static_assert(alignof(Vec) == 16);
int main() {
    Vec v{1, 2, 3, 4};
    verify::require(v.x + v.y + v.z + v.w == 10);
}
