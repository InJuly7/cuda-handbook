/* demo-meta
{
  "id": "sm90.cuda.tma.tensor_map",
  "title": "Tensor map descriptor",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "tma",
  "target": "sm_90",
  "learned": true,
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
    // 每行连续存放 16 个 int32, 行距为 16 * 4 = 64 B. 下图格内为 base 的元素下标.
    // row |   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
    //   0 |   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
    //   1 |  16  17  18  19  20  21  22  23  24  25  26  27  28  29  30  31
    //   2 |  32  33  34  35  36  37  38  39  40  41  42  43  44  45  46  47
    //   3 |  48  49  50  51  52  53  54  55  56  57  58  59  60  61  62  63
    // 从 1 开始数行列, 坐标 (x, y) = (列, 行). 元素地址为 &base[y * 16 + x].
    // 0 行, 12 列对应 (11, 0), 字节偏移 = y * 64 + x * 4 = 0 * 64 + 11 * 4 = 44 B.
    // base 是 int*, 所以目标地址为 base + 44 / sizeof(int), 即 &base[11].
    uint64_t dims[2] = {16, 4}, stride[1] = {64};
    uint32_t box[2] = {16, 4}, steps[2] = {1, 1};
    // cuTensorMapEncodeTiled(map, dataType, rank, base, globalDim, globalStrides, boxDim,
    //                       elementStrides, interleave, swizzle, l2Promotion, oobFill) 在 host 编码 TMA 描述符.
    // 将 base 的全局内存布局和 tile 访问规则写入 map, 后续 TMA 指令指定起始坐标并发起搬运.
    // map            指向 host 上按 64 B 对齐的 CUtensorMap, 接收编码结果.
    // dataType       INT32, 每个元素占 4 B, 决定相邻两列的字节距离.
    // rank           2, 表示列和行两个维度.
    // base           GPU 全局内存中首元素的地址, 需 16 B 对齐.
    // globalDim      dims = {16, 4}, 连续维在前, 依次为列数和行数.
    // globalStrides  stride = {64}, 只给出外层维度的步幅, 相邻行起点相距 64 B.
    // boxDim         box = {16, 4}, 一次搬运 16 列 x 4 行, 共 256 B.
    // elementStrides steps = {1, 1}, 在 tile 内沿列和行每次各前进 1 个元素坐标.
    // interleave     NONE, 全局内存采用普通行主序布局.
    // swizzle        NONE, 写入共享内存时按原顺序排布元素.
    // l2Promotion    NONE, 不请求扩大 L2 访问粒度.
    // oobFill        FLOAT_OOB_FILL_NONE, 使用默认越界填充模式, 从 (0, 0) 搬运整块时均在界内.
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
    // Host 检查描述符编码是否成功. 后续 TMA 指令可根据 base, dims, stride 和 box 计算访存地址.
    alignas(64) CUtensorMap map{};
    // &map 指向 host 上存放描述符的空间, input 指向 GPU 全局内存中 64 个 int 的起始地址.
    // 编码时只记录地址和布局. 之后发起搬运时才指定从哪一列, 哪一行开始.
    make_map(&map, input);
    static_assert(sizeof(CUtensorMap) == 128);
    CUDA_CHECK(cudaFree(input));
}
