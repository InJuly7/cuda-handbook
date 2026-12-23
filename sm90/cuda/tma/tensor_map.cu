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
    // TMA (Tensor Memory Accelerator) 使用 tensor map 描述 global tensor 的物理布局和每次要搬运的 tile.
    // 4 行 16 列 int32, CUDA tensor map 规定最快变化的维度在前, 所以 dims[0]=列数16, dims[1]=行数4.
    // 坐标 (x,y)=(列,行), 元素地址=base+y*64+x*4 (字节), stride[0]=64 是相邻行的字节距离.
    // box={16,4}: 一次搬运 16 列 x 4 行, 共 256 B, steps={1,1}: 每个维度逐元素访问.
    uint64_t dims[2] = {16, 4}, stride[1] = {64};
    uint32_t box[2] = {16, 4}, steps[2] = {1, 1};
    // cuTensorMapEncodeTiled(map, dataType, rank, base, globalDim, globalStrides, boxDim, elementStrides,
    // interleave, swizzle, l2Promotion, oobFill) 在 host 创建供 TMA 使用的描述符.
    // 前三个选项均为 NONE: 不交错布局, 不做 shared 地址 swizzle, 不请求 L2 提升粒度.
    // FLOAT_OOB_FILL_NONE 选择默认越界浮点填充模式; 当前 INT32 矩阵全部处于边界内.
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
    // CUtensorMap 是 128 B 不透明描述符, alignas(64) 满足 host 编码接口的 64 B 对齐要求.
    // 本例仅编码描述符并检查 API 结果, 描述符将用 base/dims/stride/box 等信息供后续 TMA 指令寻址.
    alignas(64) CUtensorMap map{};
    make_map(&map, input);
    static_assert(sizeof(CUtensorMap) == 128);
    CUDA_CHECK(cudaFree(input));
}
