/* demo-meta
{
  "id": "sm80.ptx.async.cp_async_ca_zero_fill",
  "title": "4-byte cp.async zero fill",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cp.async.ca source-size"
  ],
  "variants": [],
  "knowledge_points": [
    "Source size zero suppresses the source read and writes a zero into the destination."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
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

#define CP_ASYNC_CA_ZFILL(dst, src, bytes) asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory")
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
__global__ void cp_async_ca_zero_fill_kernel(unsigned* out) {
    __shared__ unsigned tile[32];
    int i = threadIdx.x;
    out[32 + i] = i + 17;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + i));
    // 第四个操作数是有效源数据的字节数, 偶数 lane 为 0, 奇数 lane 为 4.
    CP_ASYNC_CA_ZFILL(addr, out + 32 + i, i % 2 ? 4 : 0);
    CP_ASYNC_WAIT_ALL();
    __syncwarp();
    out[i] = tile[i];
}
int main() {
    unsigned host[64]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_ca_zero_fill_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == (i % 2 ? unsigned(i + 17) : 0u); });

    CUDA_CHECK(cudaFree(device));
}
