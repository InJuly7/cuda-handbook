/* demo-meta
{
  "id": "sm80.ptx.numeric.selp",
  "title": "PTX predicate selection",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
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

// setp.lt.u32 p,lane,16:
// .lt 表示小于比较,
// .u32 表示无符号 32 位操作数, 将 lane < 16 的布尔值写入
// .pred 寄存器 p.
// selp.u32 dst,a,b,p: 按谓词 p 选择一个 32 位无符号值写到 dst, 等价于 dst = p ? a : b, 不产生 PTX 条件跳转.
// asm 内的 {} 限定局部谓词寄存器 p 的作用域, %0=dst, %1=lane, %2=a, %3=b.
// "=r" 指定只写的 32 位输出寄存器, "r" 指定 32 位输入寄存器.
#define SELP_BY_LANE(dst, lane, a, b) asm volatile("{.reg .pred p; setp.lt.u32 p,%1,16;selp.u32 %0,%2,%3,p;}" : "=r"(dst) : "r"(lane), "r"(a), "r"(b))
__global__ void selp_kernel(int a, int b, int* out) {
    int i = threadIdx.x;
    int result;
    // 每个 lane 分别进行 setp 和 selp, 此处 a=7,b=19.
    // lane:     T0 ... T15 | T16 ... T31
    // p:         1 ...   1 |   0 ...   0
    // result:    7 ...   7 |  19 ...  19
    SELP_BY_LANE(result, i, a, b);
    out[i] = result;
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    selp_kernel<<<1, 32>>>(7, 19, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i < 16 ? 7 : 19; });

    CUDA_CHECK(cudaFree(device));
}
