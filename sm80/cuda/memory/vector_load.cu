/* demo-meta
{
  "id": "sm80.cuda.memory.vector_load",
  "title": "Vectorized memory access",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "float4",
    "int4"
  ],
  "variants": [],
  "knowledge_points": [
    "Aligned vector loads and stores preserve all four components."
  ],
  "prerequisites": [
    "sm80.cuda.memory.alignment",
    "sm80.cuda.runtime.memcpy"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

__global__ void vector_load_kernel(const float4* input, float4* output) {
    int i = threadIdx.x;
    // float4 包含 x, y, z, w 四个 FP32 分量, 大小和对齐要求均为 16 字节 (128 bit).
    // input[i] 读取一个 float4, 各 lane 读取连续且独立的 16 字节数据, 便于编译器生成向量化 load.
    float4 v = input[i];
    // make_float4(x, y, z, w) 按参数顺序构造四个分量, 每个分量加 1 后写回一个 float4.
    // lane 0 读取 (0, 1, 2, 3), 写回 (1, 2, 3, 4). lane 1 读取 (1, 2, 3, 4), 写回 (2, 3, 4, 5).
    output[i] = make_float4(v.x + 1, v.y + 1, v.z + 1, v.w + 1);
}
int main() {
    float4 host[32], result[32], *a = nullptr, *b = nullptr;
    for (int i = 0; i < 32; ++i) host[i] = make_float4(i, i + 1, i + 2, i + 3);
    CUDA_CHECK(cudaMalloc(&a, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&b, sizeof(host)));
    CUDA_CHECK(cudaMemcpy(a, host, sizeof(host), cudaMemcpyHostToDevice));
    vector_load_kernel<<<1, 32>>>(a, b);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, b, sizeof(result), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return result[i].x == i + 1 && result[i].y == i + 2 && result[i].z == i + 3 && result[i].w == i + 4; });
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
}
