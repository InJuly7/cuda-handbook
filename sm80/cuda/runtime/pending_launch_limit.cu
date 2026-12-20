/* demo-meta
{
  "id": "sm80.cuda.runtime.pending_launch_limit",
  "title": "Device launch pool limit",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceSetLimit",
    "cudaDeviceGetLimit"
  ],
  "variants": [
    "cudaLimitDevRuntimePendingLaunchCount"
  ],
  "knowledge_points": [
    "The pending-launch limit is configurable from the host; reading back confirms the runtime accepted at least the requested value."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/",
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    497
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
    size_t old = 0, actual = 0;
    // pending-launch count 限制 runtime 中尚未完成的 device 端 launch 数量.
    CUDA_CHECK(cudaDeviceGetLimit(&old, cudaLimitDevRuntimePendingLaunchCount));
    verify::require(old > 0);
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, old));
    CUDA_CHECK(cudaDeviceGetLimit(&actual, cudaLimitDevRuntimePendingLaunchCount));
    verify::require(actual >= old);
}
