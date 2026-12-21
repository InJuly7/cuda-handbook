/* demo-meta
{
  "id": "sm80.cuda.memory.alignment",
  "title": "CUDA data alignment",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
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

// __align__(n) 为类型指定对齐要求, n 为字节数. __align__(16) 要求 Vec 对象的地址是 16 的整数倍.
// Vec 包含四个 float, 每个 4 字节, 总计 16 字节, 数组中相邻 Vec 的间隔为 sizeof(Vec).
// 满足 16 字节地址对齐有利于编译器生成 128 位向量化访存指令, 常用于 float4 等向量数据布局.
struct __align__(16) Vec {
    float x, y, z, w;
};
// sizeof 查询对象占用的字节数, alignof 查询类型的地址对齐要求, 此处两者均为 16.
static_assert(sizeof(Vec) == 16);
static_assert(alignof(Vec) == 16);
int main() {
    Vec v{1, 2, 3, 4};
    verify::require(v.x + v.y + v.z + v.w == 10);
}
