/* demo-meta
{
  "id": "sm80.combination.synchronization.lamport_sentinel",
  "title": "Lamport negative-zero sentinel",
  "stage": "sm80",
  "kind": "combination",
  "topic": "synchronization",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "The producer sanitizes negative zero in valid payloads and publishes a vector; a consumer tests raw sentinels before reducing."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_global_volatile",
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
#include <cstring>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define LD_VOLATILE(dst, addr) asm volatile("ld.volatile.global.u32 %0,[%1];" : "=r"(dst) : "l"(addr) : "memory")
__global__ void lamport_sentinel_kernel(const float* in, unsigned* out) {
    int lane = threadIdx.x;
    float v = in[lane];
    unsigned payload = __float_as_uint(v);
    // 保留负零的 bit pattern 作为 sentinel, 有效数据中的负零先转换为正零.
    if (payload == 0x80000000u) payload = 0;
    out[lane] = payload;
    __syncwarp();
    unsigned read;
    LD_VOLATILE(read, out + lane);
    // 读取后检查原始 bit pattern, 判断是否仍为 sentinel.
    out[32 + lane] = read != 0x80000000u;
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i % 2 ? -0.f : float(i);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    lamport_sentinel_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        if (i >= 32) return 1u;
        float x = i % 2 ? 0.f : float(i);
        unsigned bits;
        std::memcpy(&bits, &x, sizeof(bits));
        return bits;
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
