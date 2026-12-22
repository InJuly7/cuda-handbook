/* demo-meta
{
  "id": "sm90.cuda.tma.tensor_map",
  "title": "Tensor map descriptor",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "tma",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cuTensorMapEncodeTiled"
  ],
  "variants": [],
  "knowledge_points": [
    "Driver API encodes a 2D tiled tensor with contiguous dimension first and byte strides for outer dimensions."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.malloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-driver-api/"
  ],
  "driver_api": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define CUDA_DRIVER_CHECK(call)                                                                                    \
    do {                                                                                                           \
        CUresult err = (call);                                                                                     \
        if (err != CUDA_SUCCESS) {                                                                                 \
            const char* name = nullptr;                                                                            \
            cuGetErrorName(err, &name);                                                                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n", __FILE__, __LINE__, name ? name : "unknown"); \
            std::exit(EXIT_FAILURE);                                                                               \
        }                                                                                                          \
    } while (0)

void make_map(CUtensorMap* map, int* base) {
    // 逻辑矩阵为 4 行 16 列 int32, tensor map 维度从最内层开始: dim[0]=16 (列), dim[1]=4 (行).
    // stride[0]=64 字节表示相邻两行的距离; box={16,4} 描述一次传输的 tile, steps={1,1} 逐元素访问.
    uint64_t dims[2] = {16, 4}, stride[1] = {64};
    uint32_t box[2] = {16, 4}, steps[2] = {1, 1};
    // cuTensorMapEncodeTiled(map, dataType, rank, base, globalDim, globalStrides, boxDim, elementStrides,
    // interleave, swizzle, l2Promotion, oobFill) 在 host 创建供 TMA 使用的描述符.
    // 本例不开启交错, swizzle, L2 promotion 或特殊浮点越界填充.
    CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             base,
                                             dims,
                                             stride,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

int main() {
    int* input = nullptr;
    CUDA_CHECK(cudaMalloc(&input, 64 * sizeof(int)));
    // CUtensorMap 是 128 字节不透明描述符, 编码接口要求输出地址至少 64 字节对齐.
    alignas(64) CUtensorMap map{};
    make_map(&map, input);
    static_assert(sizeof(CUtensorMap) == 128);
    CUDA_CHECK(cudaFree(input));
}
