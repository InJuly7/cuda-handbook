/* demo-meta
{
  "id": "sm80.combination.async.stream_pipeline",
  "title": "Double-buffered CUDA streams",
  "stage": "sm80",
  "kind": "combination",
  "topic": "async",
  "target": "sm_80",
  "learned": true,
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
    // 每个 slot 各有一块 host 内存, 一块 device 内存和一个 CUDA stream.
    // 4 轮工作交替使用两个 slot, 使上一轮在 GPU 执行时 CPU 可以提交下一轮.
    int *host[2]{}, *device[2]{};
    cudaStream_t streams[2]{};
    for (int slot = 0; slot < 2; ++slot) {
        // cudaHostAlloc 分配页锁定 host 内存 (物理页不会被换出), 供 GPU 异步传输.
        CUDA_CHECK(cudaHostAlloc(&host[slot], 32 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&device[slot], 32 * sizeof(int)));
        // NonBlocking stream 与 legacy 默认 stream 之间没有隐式同步关系.
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[slot], cudaStreamNonBlocking));
    }
    // round:   0      1      2      3
    // slot:    0      1      0      1
    // stream0: H2D -> kernel -> D2H | H2D -> kernel -> D2H (round 0, 2)
    // stream1: H2D -> kernel -> D2H | H2D -> kernel -> D2H (round 1, 3)
    // 两条 stream 独立排队, 硬件资源允许时, 传输和计算可以重叠.
    for (int round = 0; round < 4; ++round) {
        int slot = round % 2;
        // 例如 round=2 复用 slot=0, 必须等 round=0 的 D2H 回传结束, 才能验证和覆盖 host[0].
        CUDA_CHECK(cudaStreamSynchronize(streams[slot]));
        if (round >= 2) verify::generated(host[slot], 32, [&](int i) { return 2 * i + 3 * (round - 2); });
        for (int i = 0; i < 32; ++i) host[slot][i] = i + round;
        // round=r 时, 输入为 i+r, kernel 计算 2*(i+r)+r=2*i+3*r.
        // 例如 round=1 时, 输入 [1,2,3,...], 回传 [3,5,7,...].
        // cudaMemcpyAsync 的最后一个参数和 kernel launch 的第四个参数都指定当前 slot 的 stream.
        // 同一条 stream 按提交顺序执行 H2D, kernel, D2H, 最后一步完成后 host 才能读取结果.
        CUDA_CHECK(cudaMemcpyAsync(device[slot], host[slot], 32 * sizeof(int), cudaMemcpyHostToDevice, streams[slot]));
        stream_pipeline_kernel<<<1, 32, 0, streams[slot]>>>(device[slot], round);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(host[slot], device[slot], 32 * sizeof(int), cudaMemcpyDeviceToHost, streams[slot]));
    }
    for (int slot = 0; slot < 2; ++slot) {
        // 两个 slot 中最后保留的结果分别来自 round=2 和 round=3.
        CUDA_CHECK(cudaStreamSynchronize(streams[slot]));
        verify::generated(host[slot], 32, [&](int i) { return 2 * i + 3 * (slot + 2); });
        CUDA_CHECK(cudaStreamDestroy(streams[slot]));
        CUDA_CHECK(cudaFree(device[slot]));
        CUDA_CHECK(cudaFreeHost(host[slot]));
    }
}
