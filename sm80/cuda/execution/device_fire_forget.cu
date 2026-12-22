/* demo-meta
{
  "id": "sm80.cuda.execution.device_fire_forget",
  "title": "Independent device child streams",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaStreamFireAndForget"
  ],
  "variants": [],
  "knowledge_points": [
    "CDP2 fire-and-forget child launches do not impose ordering on other work; distinct children therefore write disjoint ranges."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    484,
    486,
    498
  ],
  "rdc": true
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

__global__ void device_fire_forget_child_kernel(int* p, int offset) { p[offset + threadIdx.x] = offset + threadIdx.x + 1; }
__global__ void device_fire_forget_parent_kernel(int* p) {
    if (threadIdx.x == 0) {
        // 父 kernel 的 T0 在 GPU 上启动两个子 kernel (CUDA Dynamic Parallelism, CDP2).
        // cudaStreamFireAndForget 是 device 专用 stream 句柄, 每次提交都独立调度.
        // offset=0 : child 写 p[0..31]  = 1..32
        // offset=32: child 写 p[32..63] = 33..64
        // 两个 child 的先后顺序没有保证, 但写入区间互不重叠, 所以结果与顺序无关.
        // 父 grid 整体完成时所有 child 也已完成, host 同步后可以读取全部 64 项.
        device_fire_forget_child_kernel<<<1, 32, 0, cudaStreamFireAndForget>>>(p, 0);
        device_fire_forget_child_kernel<<<1, 32, 0, cudaStreamFireAndForget>>>(p, 32);
    }
}
int main() {
    int host[64]{}, *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMemset(p, 0, sizeof(host)));
    device_fire_forget_parent_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFree(p));
}
