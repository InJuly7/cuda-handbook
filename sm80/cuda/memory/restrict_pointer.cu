/* demo-meta
{
  "id": "sm80.cuda.memory.restrict_pointer",
  "title": "Restrict-qualified pointers",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__restrict__"
  ],
  "variants": [],
  "knowledge_points": [
    "Independent input and output allocations meet the no-alias contract; kernel results agree with an ordinary reference."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy"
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

__global__ void restrict_pointer_kernel(const int* __restrict__ input, int* __restrict__ output) {
    // __restrict__ 用于向编译器声明指针的别名约束, input 和 output 访问的内存区域彼此独立.
    // const 表示通过 input 只读,
    // __restrict__ 使编译器能够排除 output 写入影响 input 读取的可能性, 即 output 不会写入到 input 空间
    // 编译器据此可以复用已加载的值, 调整访存指令调度, 或进行其他合法的访存优化.
    // 如果调用时 input 和 output 的访问区域重叠并违反约束, 可能导致未定义行为.
    int i = threadIdx.x;
    output[i] = input[i] + 1;
}
int main() {
    int src[32], dst[32]{}, *a = nullptr, *b = nullptr;
    for (int i = 0; i < 32; ++i) src[i] = i;
    // 分别分配两个设备数组, 实际满足 kernel 对 input 和 output 的别名约束.
    CUDA_CHECK(cudaMalloc(&a, sizeof(src)));
    CUDA_CHECK(cudaMalloc(&b, sizeof(dst)));
    CUDA_CHECK(cudaMemcpy(a, src, sizeof(src), cudaMemcpyHostToDevice));
    restrict_pointer_kernel<<<1, 32>>>(a, b);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(dst, b, sizeof(dst), cudaMemcpyDeviceToHost));
    verify::generated(dst, [&](int i) { return src[i] + 1; });
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
}
