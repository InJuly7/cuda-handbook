/* demo-meta
{
  "id": "sm90.cuda.runtime.driver_entry_point",
  "title": "Driver entry point lookup",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "cudaGetDriverEntryPointByVersion"
  ],
  "variants": [],
  "knowledge_points": [
    "Versioned lookup returns a callable pointer for cuTensorMapEncodeTiled."
  ],
  "prerequisites": [
    "sm90.cuda.tma.tensor_map"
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
#include <cuda.h>

// CUDA_CHECK(call): 检查 CUDA Runtime API 调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

int main() {
    void* pointer = nullptr;
    cudaDriverEntryPointQueryResult query{};
    // "cuTensorMapEncodeTiled" 是函数名字符串, 告诉驱动要查找哪个函数.
    // &pointer 让驱动把找到的函数地址写进 pointer.
    // 12000 表示按 CUDA 12.0 的接口版本查找.
    // 0 表示使用默认查询选项.
    // &query 让驱动把查询状态写进 query, 例如查询成功或找不到函数.
    // 这里只检查查询结果. 要调用该函数, 还需把 pointer 转成与函数签名匹配的函数指针.
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &pointer, 12000, 0, &query));
    // CUDA_CHECK 检查 API 的返回值, verify::require 再核对符号查询状态和返回地址.
    verify::require(query == cudaDriverEntryPointSuccess && pointer != nullptr);
}
