/* demo-meta
{
  "id": "sm90.cuda.runtime.driver_entry_point",
  "title": "Driver entry point lookup",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": false,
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
    // cudaGetDriverEntryPointByVersion(symbol,&funcPtr,cudaVersion,flags,&status) 动态查询 Driver API 的函数指针.
    // symbol="cuTensorMapEncodeTiled", cudaVersion=12000 (12*1000+0*10, 表示 CUDA 12.0 接口版本).
    // flags=0 使用默认查询语义, &pointer 接收函数地址, &query 接收查询结果 (例如成功或符号未找到).
    // API 调用成功还需要 query==cudaDriverEntryPointSuccess 且 pointer 非空, 才表示找到对应接口.
    // 本例仅验证地址可查询, 真正调用需要转换为与该 Driver API 一致的函数指针类型.
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &pointer, 12000, 0, &query));
    verify::require(query == cudaDriverEntryPointSuccess && pointer != nullptr);
}
