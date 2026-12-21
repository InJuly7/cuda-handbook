/* demo-meta
{
  "id": "sm80.cuda.memory.device_symbol",
  "title": "Device global symbol",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__device__ variable",
    "cudaMemcpyToSymbol",
    "cudaMemcpyFromSymbol"
  ],
  "variants": [],
  "knowledge_points": [
    "A device-scope symbol is shared across kernel launches and can be updated and read through the symbol copy APIs."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.runtime.memcpy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    124,
    125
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

// 文件作用域的 device symbol 在多次 kernel launch 之间持续存在, host 可以通过 symbol API 按名称访问.
__device__ int device_counter;
__global__ void device_symbol_kernel() { atomicAdd(&device_counter, 1); }
int main() {
    int initial = 7, result = 0;
    // cudaMemcpyToSymbol(symbol, src, count, offset = 0, kind = cudaMemcpyHostToDevice).
    // symbol 是目标设备变量, src 是源内存地址, count 是复制的字节数.
    // offset 是从 symbol 起始地址算起的字节偏移, kind 指定复制方向.
    // 将 host 变量 initial 的 4 字节数据复制到 device_counter, 使 device_counter = 7.
    CUDA_CHECK(cudaMemcpyToSymbol(device_counter, &initial, sizeof(initial)));
    // 两次 kernel 各有 32 个线程对同一个 device_counter 加 1, 最终结果为 7 + 32 + 32 = 71.
    device_symbol_kernel<<<1, 32>>>();
    CUDA_CHECK(cudaGetLastError());
    device_symbol_kernel<<<1, 32>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    // cudaMemcpyFromSymbol(dst, symbol, count, offset = 0, kind = cudaMemcpyDeviceToHost).
    // 将 device_counter 的 4 字节数据复制到 host 变量 result, 使 result = 71.
    CUDA_CHECK(cudaMemcpyFromSymbol(&result, device_counter, sizeof(result)));
    verify::require(result == 71);
}
