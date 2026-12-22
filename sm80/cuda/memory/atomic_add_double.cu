/* demo-meta
{
  "id": "sm80.cuda.memory.atomic_add_double",
  "title": "Double precision atomic sum",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "atomicAdd(double*)"
  ],
  "variants": [],
  "knowledge_points": [
    "SM80 supports atomic addition for double; exact small integer increments have deterministic final sum."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.numeric.double_precision"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    214,
    514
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

// atomicAdd(double* address, double value) 从 CC 6.0 开始支持 FP64.
// 对 *address 进行原子的读旧值, 加 value, 写回新值, 返回本次加法的旧值.
// 32 个 lane 共享同一个 out[0], 每个 lane 加 1.0, 原子操作防止并发写回覆盖其他 lane 的增量.
// 初值为 0.0, 一种可能的更新顺序: 0.0 -> 1.0 -> 2.0 -> ... -> 32.0.
// lane 的执行顺序不确定, 这里的所有整数中间值均可用 double 精确表示, 最终值始终为 32.0.
__global__ void atomic_add_double_kernel(double* out) { atomicAdd(out, 1.0); }
int main() {
    double host[1]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    atomic_add_double_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 32.0);
    CUDA_CHECK(cudaFree(device));
}
