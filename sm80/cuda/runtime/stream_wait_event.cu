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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void stream_wait_event_kernel(int* p) { p[threadIdx.x] = threadIdx.x + 4; }
int main() {
    int *p = nullptr, *host = nullptr;
    cudaStream_t producer{}, consumer{};
    cudaEvent_t ready{};
    check(cudaMalloc(&p, 32 * sizeof(int)));
    check(cudaMallocHost(&host, 32 * sizeof(int)));
    check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    stream_wait_event_kernel<<<1, 32, 0, producer>>>(p);
    check(cudaGetLastError());
    check(cudaEventRecord(ready, producer));
    check(cudaStreamWaitEvent(consumer, ready, 0));
    check(cudaMemcpyAsync(host, p, 32 * sizeof(int), cudaMemcpyDeviceToHost, consumer));
    check(cudaStreamSynchronize(consumer));
    verify::generated(host, 32, [&](int i) { return i + 4; });
    check(cudaEventDestroy(ready));
    check(cudaStreamDestroy(producer));
    check(cudaStreamDestroy(consumer));
    check(cudaFreeHost(host));
    check(cudaFree(p));
}
