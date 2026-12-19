/* demo-meta
{
  "id": "sm80.cuda.numeric.bitcast",
  "title": "Float integer bit interpretation",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_80",
  "learned": false,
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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}


__global__ void demo(int* out) {
    unsigned bits = __float_as_uint(1.0f);
    float value = __uint_as_float(bits);
    out[threadIdx.x] = (bits == 0x3f800000u && value == 1.0f &&
                          __float_as_int(__int_as_float(0x3f800000)) == 0x3f800000);
}

int main() {
    int* device = nullptr;
    int host[32]{};
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));

    demo<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i) {
        assert(host[i] == 1);
    }
    check(cudaFree(device));
}
