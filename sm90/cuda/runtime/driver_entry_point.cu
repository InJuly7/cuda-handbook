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
    // cudaGetDriverEntryPointByVersion(symbol,&funcPtr,cudaVersion,flags,&status) 查询指定版本的 Driver API 函数地址.
    // 12000 表示 CUDA 12.0 接口, flags=0 使用默认行为; 除 cudaError_t 外还需检查 query result 和指针.
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &pointer, 12000, 0, &query));
    verify::require(query == cudaDriverEntryPointSuccess && pointer != nullptr);
}
