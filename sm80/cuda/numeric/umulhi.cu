/* demo-meta
{
  "id": "sm80.cuda.numeric.umulhi",
  "title": "__umulhi",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__umulhi"
  ],
  "variants": [],
  "knowledge_points": [
    "Unsigned multiply-high returns the upper 32 bits of the full product."
  ],
  "prerequisites": [],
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

// __umulhi 返回两个无符号整数完整 64 位乘积的高 32 位.
// __umulhi(unsigned x, unsigned y) 等价于 (static_cast<unsigned long long>(x) * y) >> 32.
// n = lane + 1 (1~32), 0xffffffff=2^32-1, (2^32 - 1) * n = (n<<32) - n (必须先将 n 扩展到 64 位).
// n 左移 32 位后, 高 32 位为 n, 低 32 位为 0. 减去 n 时向高 32 位借 1, 所以高位变为 n - 1 = lane.
// 以 T2 为例, n=3, 用十六进制表示 64 位数据 (| 分隔高/低 32 位):
//  3ull << 32 = 0x00000003 | 00000000
//  减去 3     = 0x00000000 | 00000003
//  乘积       = 0x00000002 | fffffffd
//  乘积 >> 32 = 0x00000002, 即 __umulhi(0xffffffffu, 3u) = 2.
__global__ void umulhi_kernel(const unsigned* in, unsigned* out) { out[threadIdx.x] = __umulhi(0xffffffffu, in[threadIdx.x]); }
int main() {
    unsigned host[32]{}, *device = nullptr;
    unsigned host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    umulhi_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return static_cast<unsigned>((0xffffffffull * (i + 1)) >> 32); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
