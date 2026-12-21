/* demo-meta
{
  "id": "sm80.cuda.memory.managed_symbol",
  "title": "Managed global symbol",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__managed__"
  ],
  "variants": [],
  "knowledge_points": [
    "A __managed__ variable can be named on host and device, with synchronization before the host reads device writes."
  ],
  "prerequisites": [
    "sm80.cuda.memory.managed_memory",
    "sm80.cuda.memory.device_symbol"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    508,
    509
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

// __managed__ 声明统一内存中的全局变量, host 和 device 可以直接使用同一个变量名访问它.
__managed__ int value;
__global__ void managed_symbol_kernel() {
    // 32 个线程共享 value, 每个线程原子累加 1, 最终增加 32.
    atomicAdd(&value, 1);
}
int main() {
    // CPU 直接给 managed 全局变量赋值, 无需 cudaMemcpyToSymbol.
    value = 3;
    managed_symbol_kernel<<<1, 32>>>();
    CUDA_CHECK(cudaGetLastError());
    // GPU 完成更新后 CPU 直接读取 value, 得到 3 + 32 = 35.
    CUDA_CHECK(cudaDeviceSynchronize());
    verify::require(value == 35);
}
