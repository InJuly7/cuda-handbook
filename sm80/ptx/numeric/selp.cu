/* demo-meta
{
  "id": "sm80.ptx.numeric.selp",
  "title": "PTX predicate selection",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "selp.u32",
    "setp.lt.u32"
  ],
  "variants": [],
  "knowledge_points": [
    "setp creates a predicate and selp chooses between two distinct register values without branching."
  ],
  "prerequisites": [
    "sm80.ptx.numeric.mov_b32"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// setp.lt.u32 p,lane,16 将无符号比较结果写入谓词 p; selp.u32 dst,a,b,p 在 p 为 true 时取 a, 否则取 b.
// 局部 {} 作用域内声明 .pred 寄存器, "=r"/"r" 分别为 32 位输出/输入.
#define SELP_BY_LANE(dst, lane, a, b) asm volatile("{.reg .pred p; setp.lt.u32 p,%1,16;selp.u32 %0,%2,%3,p;}" : "=r"(dst) : "r"(lane), "r"(a), "r"(b))
__global__ void selp_kernel(int* out) {
    int i = threadIdx.x;
    int result;
    // setp 生成 lane < 16 的谓词, selp 在 true 时选 7, 否则选 19.
    SELP_BY_LANE(result, i, 7, 19);
    out[i] = result;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    selp_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 16 ? 7 : 19; });

    CUDA_CHECK(cudaFree(device));
}
