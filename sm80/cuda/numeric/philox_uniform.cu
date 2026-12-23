/* demo-meta
{
  "id": "sm80.cuda.numeric.philox_uniform",
  "title": "Philox device RNG",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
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
    // curand_init(seed, subsequence, offset, &state) 初始化 Philox 伪随机数生成器的状态.
    // seed=123 确定一条可复现的随机数序列, 该序列划分为等长的子序列, 每段包含 2^66 个 32-bit 随机数.
    // subsequence=i 选择第 i 个子序列, 使每个 lane 使用不同的子序列.
    // offset 指定子序列内从第几个随机数开始取数, 由 0 开始编号.
    // 全序列的起始取数位置 = subsequence * 2^66 + offset.
    // Philox 基于计数器, 可以直接计算该位置的随机数.
    // 同一个 lane 的 3 份状态如下, Rk 表示本 lane 子序列的第 k 个随机数 (由 0 开始编号):
    // state:  a           b           c
    // offset: 0           0           128
    // 取值:   R0..R3      R0..R3      R128..R131
    curand_init(123, i, 0, &a);
    curand_init(123, i, 0, &b);
    curand_init(123, i, 128, &c);
    // curand_uniform4(&state) 一次返回 float4 (x,y,z,w 四个浮点数), 每个值在 (0,1] 内均匀分布.
    // 每次调用只推进传入的 state, 一次推进 4 个随机数的位置.
    // a,b 是独立的状态, 首次调用各返回 R0..R3. 再次使用 &a 调用才会返回 R4..R7.
    float4 x = curand_uniform4(&a), y = curand_uniform4(&b), z = curand_uniform4(&c);
    // 验证 a,b 初始状态一致所以生成的 4 个值完全相同, c 从不同位置开始, 本例前两个值至少一项不同.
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
