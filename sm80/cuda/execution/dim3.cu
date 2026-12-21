/* demo-meta
{
  "id": "sm80.cuda.execution.dim3",
  "title": "Multidimensional launches",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "dim3"
  ],
  "variants": [],
  "knowledge_points": [
    "dim3 describes 3D grid and block sizes; x is the fastest-varying thread dimension."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index",
    "sm80.cuda.execution.grid_dim"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    70,
    75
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

__global__ void dim3_kernel(int* out) {
    // 将 3D thread 坐标 (x, y, z) 展开为 block 内线性编号, x 维变化最快, 其次 y, 最后 z.
    // blockDim = (4, 4, 2), 每个 block 有 32 个线程. threadIdx = (1, 2, 1) -> local = 1 + 4 * (2 + 4 * 1) = 25.
    unsigned local = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    // 将 3D block 坐标按同样规则展开, gridDim = (2, 2, 2), blockIdx = (1, 0, 1) -> block = 5.
    unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    // 全局线性索引 = block * 每个 block 的线程数 + local, 范围 0~255.
    out[block * 32 + local] = int(block * 32 + local + 1);
}
int main() {
    int host[256]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    // dim3(x, y, z) 指定 grid 和 block 的三个维度大小, 未提供的维度默认为 1.
    // grid 有 2 * 2 * 2 = 8 个 block, 每个 block 有 4 * 4 * 2 = 32 个线程, 合计 256 个线程.
    dim3_kernel<<<dim3(2, 2, 2), dim3(4, 4, 2)>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFree(device));
}
