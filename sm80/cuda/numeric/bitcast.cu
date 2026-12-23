/* demo-meta
{
  "id": "sm80.cuda.numeric.bitcast",
  "title": "Float integer bit interpretation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__float_as_uint",
    "__uint_as_float",
    "__float_as_int",
    "__int_as_float"
  ],
  "variants": [],
  "knowledge_points": [
    "Float-to-integer bit casts preserve the underlying IEEE 754 bits."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-math-api/"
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

__global__ void bitcast_kernel(float input, int input_bits, int* out) {
    // 将 FP32 的位模式重新解释为无符号整数, 不进行数值转换.
    unsigned bits = __float_as_uint(input);
    float value = __uint_as_float(bits);
    out[threadIdx.x] = (bits == 0x3f800000u && value == 1.0f && __float_as_int(__int_as_float(input_bits)) == 0x3f800000);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    bitcast_kernel<<<1, 32>>>(1.0f, 0x3f800000, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
