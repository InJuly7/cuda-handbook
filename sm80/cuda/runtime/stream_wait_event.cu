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

__global__ void stream_wait_event_kernel(int* p) {
    // producer 中的 32 个线程生成 p[0]=4, p[1]=5, ..., p[31]=35.
    p[threadIdx.x] = threadIdx.x + 4;
}
int main() {
    int *p = nullptr, *host = nullptr;
    cudaStream_t producer{}, consumer{};
    cudaEvent_t ready{};
    CUDA_CHECK(cudaMalloc(&p, 32 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&host, 32 * sizeof(int)));
    // 创建两个无隐式等待关系的 stream. producer 负责写入, consumer 负责取回数据.
    CUDA_CHECK(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    // cudaEventDisableTiming 不记录时间戳, ready 只用于表示任务是否完成.
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    stream_wait_event_kernel<<<1, 32, 0, producer>>>(p);
    CUDA_CHECK(cudaGetLastError());
    // cudaEventRecord(event, stream): 当 producer 中此前提交的 kernel 完成后, ready 才完成.
    CUDA_CHECK(cudaEventRecord(ready, producer));
    // cudaStreamWaitEvent(stream, event, flags): 让 consumer 后续任务等待 ready, flags 取 0.
    // 该调用建立 GPU 端的跨 stream 依赖, CPU 可以继续提交 D2H 拷贝.
    CUDA_CHECK(cudaStreamWaitEvent(consumer, ready, 0));
    // producer: kernel -> ready, consumer: 等待 ready -> D2H 拷贝, 保证复制的是 4~35.
    CUDA_CHECK(cudaMemcpyAsync(host, p, 32 * sizeof(int), cudaMemcpyDeviceToHost, consumer));
    CUDA_CHECK(cudaStreamSynchronize(consumer));
    verify::generated(host, 32, [&](int i) { return i + 4; });
    CUDA_CHECK(cudaEventDestroy(ready));
    CUDA_CHECK(cudaStreamDestroy(producer));
    CUDA_CHECK(cudaStreamDestroy(consumer));
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaFree(p));
}
