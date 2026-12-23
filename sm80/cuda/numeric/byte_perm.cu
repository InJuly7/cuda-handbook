/* demo-meta
{
  "id": "sm80.cuda.numeric.byte_perm",
  "title": "__byte_perm",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__byte_perm"
  ],
  "variants": [],
  "knowledge_points": [
    "Selector nibbles select bytes from two 32-bit input words."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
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

// __byte_perm(x, y, s) 从两个 32 位整数的 8 个字节中选出 4 个字节, 拼成一个 32 位整数.
// x 从最低 8 bit 到最高 8 bit 固定编号为 0~3, y 按相同方式编号为 4~7.
// 当前输入的字节布局 (每个字节由两个十六进制数字表示):
//             y = 0x11223344 | x = 0xAABBCCDD
// 字节编号:    7   6   5   4 |  3   2   1   0
// 字节数值:   11  22  33  44 | AA  BB  CC  DD
// s 的每个十六进制数字占 4 bit, 忽略最高 1 bit, 取低 3 bit 作为字节编号.
// 选择器:       E     4     A     0
// 二进制:      1110  0100  1010  0000
// 低 3 bit:     110   100   010   000
// 字节编号:      6     4     2     0
// 结果字节:     22    44    BB    DD  -> 0x2244BBDD
__global__ void byte_perm_kernel(unsigned a, unsigned b, unsigned* out) { out[threadIdx.x] = __byte_perm(a, b, 0xE4A0); }
int main() {
    unsigned host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    byte_perm_kernel<<<1, 32>>>(0xAABBCCDDu, 0x11223344u, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 0x2244BBDDu);

    CUDA_CHECK(cudaFree(device));
}
