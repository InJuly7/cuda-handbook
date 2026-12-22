/* demo-meta
{
  "id": "sm80.cuda.runtime.pending_launch_limit",
  "title": "Device launch pool limit",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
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
    // cudaDeviceGetLimit(pValue, limit): 返回当前设备指定 runtime 限额的实际值.
    // cudaLimitDevRuntimePendingLaunchCount 代表尚未完成的 device 端 kernel launch 数量的上限.
    CUDA_CHECK(cudaDeviceGetLimit(&old, cudaLimitDevRuntimePendingLaunchCount));
    verify::require(old > 0);
    // cudaDeviceSetLimit(limit, value): 请求设置限额, 这里使用刚查询的 old, 保持原有请求值.
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, old));
    // CUDA runtime 可能根据设备要求调整请求值, 再次查询实际限额并验证 actual >= old.
    CUDA_CHECK(cudaDeviceGetLimit(&actual, cudaLimitDevRuntimePendingLaunchCount));
    // old 是当前配置的最大 pending launch 数量, 设备允许的上限可能更高.
    verify::require(actual >= old);
}
