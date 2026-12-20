/* demo-meta
{
  "id": "sm80.combination.async.stream_pipeline",
  "title": "Double-buffered CUDA streams",
  "stage": "sm80",
  "kind": "combination",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Two pinned host buffers and two device buffers allow independent transfer/compute chains. Each stream is synchronized before reusing its slot."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.pinned_host_alloc",
    "sm80.cuda.runtime.stream_flags",
    "sm80.cuda.runtime.stream_wait_event"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    469,
    476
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

__global__ void stream_pipeline_kernel(int* p, int offset) {
    int t = threadIdx.x;
    p[t] = p[t] * 2 + offset;
}
int main() {
    // 每个 stream 拥有一对 host/device buffer, 用于传输, 计算和回传.
    int *host[2]{}, *device[2]{};
    cudaStream_t streams[2]{};
    for (int slot = 0; slot < 2; ++slot) {
        CUDA_CHECK(cudaHostAlloc(&host[slot], 32 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&device[slot], 32 * sizeof(int)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[slot], cudaStreamNonBlocking));
    }
    for (int round = 0; round < 4; ++round) {
        int slot = round % 2;
        // 同一 slot 上一轮操作完成后, 才能读取结果或复用 buffer.
        CUDA_CHECK(cudaStreamSynchronize(streams[slot]));
        if (round >= 2) verify::generated(host[slot], 32, [&](int i) { return 2 * i + 3 * (round - 2); });
        for (int i = 0; i < 32; ++i) host[slot][i] = i + round;
        CUDA_CHECK(cudaMemcpyAsync(device[slot], host[slot], 32 * sizeof(int), cudaMemcpyHostToDevice, streams[slot]));
        stream_pipeline_kernel<<<1, 32, 0, streams[slot]>>>(device[slot], round);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(host[slot], device[slot], 32 * sizeof(int), cudaMemcpyDeviceToHost, streams[slot]));
    }
    for (int slot = 0; slot < 2; ++slot) {
        CUDA_CHECK(cudaStreamSynchronize(streams[slot]));
        verify::generated(host[slot], 32, [&](int i) { return 2 * i + 3 * (slot + 2); });
        CUDA_CHECK(cudaStreamDestroy(streams[slot]));
        CUDA_CHECK(cudaFree(device[slot]));
        CUDA_CHECK(cudaFreeHost(host[slot]));
    }
}
