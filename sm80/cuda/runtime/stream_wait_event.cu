/* demo-meta
{
  "id": "sm80.cuda.runtime.stream_wait_event",
  "title": "Cross-stream event dependency",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaStreamWaitEvent"
  ],
  "variants": [
    "cudaEventCreateWithFlags",
    "cudaEventDisableTiming"
  ],
  "knowledge_points": [
    "A wait recorded in a consumer stream delays its copy until the producer stream event completes."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream_flags",
    "sm80.cuda.runtime.event",
    "sm80.cuda.runtime.pinned_host_alloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    470,
    475,
    512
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

__global__ void stream_wait_event_kernel(int* p) { p[threadIdx.x] = threadIdx.x + 4; }
int main() {
    int *p = nullptr, *host = nullptr;
    cudaStream_t producer{}, consumer{};
    cudaEvent_t ready{};
    CUDA_CHECK(cudaMalloc(&p, 32 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&host, 32 * sizeof(int)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    stream_wait_event_kernel<<<1, 32, 0, producer>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ready, producer));
    // 让 consumer stream 中后续的任务等待 producer 记录的 event 完成.
    CUDA_CHECK(cudaStreamWaitEvent(consumer, ready, 0));
    CUDA_CHECK(cudaMemcpyAsync(host, p, 32 * sizeof(int), cudaMemcpyDeviceToHost, consumer));
    CUDA_CHECK(cudaStreamSynchronize(consumer));
    verify::generated(host, 32, [&](int i) { return i + 4; });
    CUDA_CHECK(cudaEventDestroy(ready));
    CUDA_CHECK(cudaStreamDestroy(producer));
    CUDA_CHECK(cudaStreamDestroy(consumer));
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaFree(p));
}
