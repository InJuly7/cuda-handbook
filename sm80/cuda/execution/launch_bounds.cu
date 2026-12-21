/* demo-meta
{
  "id": "sm80.cuda.execution.launch_bounds",
  "title": "Kernel launch bounds",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__launch_bounds__"
  ],
  "variants": [],
  "knowledge_points": [
    "A kernel annotated with a 32-thread maximum reports that launch limit."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.function_attributes"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

// __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor) 为编译器提供 kernel 的启动约束.
// maxThreadsPerBlock: 每个 block 的最大线程数 (32), 超过该上限启动 kernel 会失败.
// minBlocksPerMultiprocessor: 可选参数, 指定希望同时常驻每个 SM 的最少 block 数, 影响寄存器分配策略.
// 编译器根据这些约束控制每个线程使用的寄存器资源, 留出所需的 SM 资源.
__global__ __launch_bounds__(32) void launch_bounds_kernel(int* out) { out[threadIdx.x] = threadIdx.x; }
int main() {
    cudaFuncAttributes attr{};
    // 查询当前 GPU 上该 kernel 的启动限制, 无需实际启动 kernel, 验证 maxThreadsPerBlock 为 32.
    CUDA_CHECK(cudaFuncGetAttributes(&attr, launch_bounds_kernel));
    verify::require(attr.maxThreadsPerBlock == 32);
}
