/* demo-meta
{
  "id": "sm80.cuda.execution.device_printf",
  "title": "Device printf",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "device printf"
  ],
  "variants": [],
  "knowledge_points": [
    "A device thread emits a diagnostic; device synchronization flushes output and the return value counts processed arguments."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511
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

__global__ void device_printf_kernel(int* out) {
    // 仅 T0 调用 printf, 输出一行 lane=0. GPU printf 先把输出信息写入缓冲区.
    // 返回值为成功处理的格式参数个数, 此处只有 int(threadIdx.x) 一个参数, 所以 out[0]=1.
    // 多线程同时 printf 时, 输出行的顺序由 GPU 调度决定.
    if (threadIdx.x == 0) out[0] = printf("lane=%d\n", int(threadIdx.x));
}
int main() {
    int host[1]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_printf_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    // host 同步等待 kernel 完成, 并刷新 device printf 的缓冲输出.
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
