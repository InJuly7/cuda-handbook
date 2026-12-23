/* demo-meta
{
  "id": "sm80.cuda.numeric.bfloat162_conversion",
  "title": "Packed BF16 pair conversion",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__float22bfloat162_rn",
    "__bfloat1622float2",
    "__floats2bfloat162_rn"
  ],
  "variants": [],
  "knowledge_points": [
    "Two BF16 values can be converted together and unpacked without changing exactly representable inputs."
  ],
  "prerequisites": [
    "sm80.cuda.numeric.bfloat16_conversion"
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
#include <cuda_bf16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void bfloat162_conversion_kernel(const float2* in, float* out) {
    float2 x = in[threadIdx.x];
    // 将两个 FP32 分量封装为一对 BF16, 分别进行最近舍入.
    // __float22bfloat162_rn(float2) 和 __floats2bfloat162_rn(float, float) 都按 nearest-even 舍入,
    // 分别把 x/y 放入 packed 32 位值的低/高 16 位.
    __nv_bfloat162 pair = (threadIdx.x % 2) ? __float22bfloat162_rn(x) : __floats2bfloat162_rn(x.x, x.y);
    // __bfloat1622float2 将两个 BF16 分量各自扩展为 FP32; 这里 -31~31 的整数均可精确表示.
    float2 y = __bfloat1622float2(pair);
    out[2 * threadIdx.x] = y.x;
    out[2 * threadIdx.x + 1] = y.y;
}
int main() {
    float host[64]{}, *device = nullptr;
    float2 host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = make_float2(float(i), -float(i));
    float2* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    bfloat162_conversion_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return (i % 2 ? -1 : 1) * float(i / 2); });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
