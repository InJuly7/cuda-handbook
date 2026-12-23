/* demo-meta
{
  "id": "sm80.cuda.runtime.function_attributes",
  "title": "Kernel function attributes",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaFuncGetAttributes",
    "cudaFuncSetAttribute"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaFuncGetAttributes returns launch limits; cudaFuncSetAttribute configures dynamic shared memory."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.device_properties"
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void function_attributes_kernel(const int* in, int* out) {
    extern __shared__ int shared[];
    shared[threadIdx.x] = in[threadIdx.x];
    out[threadIdx.x] = shared[threadIdx.x];
}

int main() {
    cudaFuncAttributes attr{};
    // 查询指定 kernel 在当前 GPU 上的资源占用和启动限制, 无需实际启动 kernel.
    // 第一个参数 &attr 用于接收属性, 第二个参数是要查询的 __global__ 函数名.
    // attr 中还有 numRegs (每线程寄存器数), sharedSizeBytes (每 block 静态共享内存字节数) 等信息.
    CUDA_CHECK(cudaFuncGetAttributes(&attr, function_attributes_kernel));
    // maxThreadsPerBlock 是该 kernel 每个 block 允许启动的最大线程数, 这里验证至少支持一个 warp.
    verify::require(attr.maxThreadsPerBlock >= 32);
    // 设置该 kernel 每个 block 允许使用的最大 dynamic shared memory 字节数.
    CUDA_CHECK(cudaFuncSetAttribute(function_attributes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024));
    // 重新查询属性, 确认 dynamic shared memory 上限至少为 1024 字节.
    // 实际申请的字节数由启动 kernel 时 <<<grid, block, shared_bytes>>> 的第三个参数指定.
    CUDA_CHECK(cudaFuncGetAttributes(&attr, function_attributes_kernel));
    verify::require(attr.maxDynamicSharedSizeBytes >= 1024);
}
