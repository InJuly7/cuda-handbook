/* demo-meta
{
  "id": "sm80.cuda.execution.extended_lambda",
  "title": "CUDA extended lambda",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "extended device lambda"
  ],
  "variants": [],
  "knowledge_points": [
    "A host-created device lambda captures an integer by value and is passed as a callable to a kernel template."
  ],
  "prerequisites": [
    "sm80.cuda.execution.function_qualifiers"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    511
  ],
  "extended_lambda": true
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

template <class F>
__global__ void extended_lambda_kernel(const int* in, int* out, F f) {
    // F 由传入的 lambda 类型推导得到, 每个 lane 读取输入并调用 f(value).
    out[threadIdx.x] = f(in[threadIdx.x]);
}
int main() {
    int bias = 7, host[32]{}, *p = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    // 需要 nvcc --extended-lambda, 允许在 host 代码中定义带 __device__ 的 lambda.
    // [bias] 按值捕获: 生成的 lambda 对象 fn 保存 bias 的副本 7, 并随 kernel 参数传给 GPU.
    // __device__ 指定 fn 的函数体在 GPU 执行. value 由 kernel 传入, bias 来自捕获的副本.
    // lane:    T0 T1 T2 T3 ...
    // f(i):     7  9 11 13 ... (2*i+7)
    auto fn = [bias] __device__(int value) { return 2 * value + bias; };
    extended_lambda_kernel<<<1, 32>>>(device_in, p, fn);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 2 * i + 7; });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
