/* demo-meta
{
  "id": "sm80.cuda.numeric.philox_uniform",
  "title": "Philox device RNG",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "curand_init",
    "curand_uniform4",
    "curandStatePhilox4_32_10_t"
  ],
  "variants": [],
  "knowledge_points": [
    "Equal seed, sequence and offset reproduce all four draws; advancing an offset changes the generated stream."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/curand/device-api-overview.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <curand_kernel.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void philox_uniform_kernel(int* out) {
    int i = threadIdx.x;
    curandStatePhilox4_32_10_t a, b, c;
    // seed, sequence 和 offset 共同确定 Philox 随机序列, 初始状态相同会生成相同结果.
    // curand_init(seed, subsequence, offset, state) 初始化 Philox 生成状态, 每个 lane 选择独立 subsequence.
    // offset 跳过序列中的位置, 本例第三个 state 跳过 128, 用于验证序列推进.
    curand_init(123, i, 0, &a);
    curand_init(123, i, 0, &b);
    curand_init(123, i, 128, &c);
    // curand_uniform4 一次生成四个均匀分布的随机数, 并推进各生成器的状态.
    // curand_uniform4(state) 返回 float4, 各分量均匀分布于 (0,1], 调用后更新 state.
    float4 x = curand_uniform4(&a), y = curand_uniform4(&b), z = curand_uniform4(&c);
    out[i] = (x.x == y.x && x.y == y.y && x.z == y.z && x.w == y.w && x.x > 0 && x.x <= 1 && (x.x != z.x || x.y != z.y));
}
int main() {
    int host[32]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    philox_uniform_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
}
