/* demo-meta
{
  "id": "sm80.cuda.runtime.event",
  "title": "CUDA event timing",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaEventCreate",
    "cudaEventRecord",
    "cudaEventSynchronize",
    "cudaEventElapsedTime",
    "cudaEventDestroy"
  ],
  "variants": [],
  "knowledge_points": [
    "Events recorded in a stream establish ordering and report elapsed milliseconds."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream"
  ],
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

__global__ void event_timing_kernel(int* data) { data[threadIdx.x] = 42; }

int main() {
    constexpr int elements = 32;
    int* device = nullptr;
    int host[elements] = {};
    cudaStream_t stream{};
    cudaEvent_t start{}, end{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    // 在同一 stream 中记录 start, 提交 kernel, 再记录 end.
    CUDA_CHECK(cudaEventRecord(start, stream));
    event_timing_kernel<<<1, elements, 0, stream>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(end, stream));
    // 等待 end 完成, 此时该 stream 中的 kernel 也已完成.
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = -1;
    // 已完成的两个计时 event 之间的时间以毫秒为单位.
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
    verify::require(ms >= 0);
    std::printf("Kernel elapsed time: %.6f ms\n", ms);
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 42);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(device));
}
