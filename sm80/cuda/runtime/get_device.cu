/* demo-meta
{
  "id": "sm80.cuda.runtime.get_device",
  "title": "Device selection",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaGetDeviceCount",
    "cudaSetDevice",
    "cudaGetDevice"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaSetDevice changes the current device; cudaGetDevice retrieves it."
  ],
  "prerequisites": [],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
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

int main() {
    int count = 0, device = -1;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    verify::require(count > 0);
    // 将编号 0 的 device 设置为当前 host 线程使用的 device.
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaGetDevice(&device));
    verify::require(device == 0);
}
