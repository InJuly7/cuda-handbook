/* demo-meta
{
  "id": "sm80.cuda.runtime.unified_addressing",
  "title": "Unified virtual addresses",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaPointerGetAttributes",
    "cudaMemcpyDefault"
  ],
  "variants": [],
  "knowledge_points": [
    "cudaPointerGetAttributes classifies allocated device and host pointers; cudaMemcpyDefault infers the transfer direction."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.memcpy",
    "sm80.cuda.runtime.pinned_host_alloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    506,
    508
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
    int *device = nullptr, *host = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&host, sizeof(int)));
    cudaPointerAttributes d{}, h{};
    // Unified Virtual Addressing (UVA) 在同一虚拟地址空间中为 host 内存和 GPU 内存分配地址.
    // CPU DRAM 中 int 的虚拟地址为 host, GPU 显存中 int 的虚拟地址为 device, 它们是不同的分配.
    // 指针的数值本身可以用于查询内存类型, CUDA runtime 根据其地址范围判断数据位于哪里.
    // virtual address space (UVA)
    // +-----------------------+-----------------------+
    // | host -> CPU DRAM      | device -> GPU VRAM    |
    // +-----------------------+-----------------------+
    // cudaMallocHost 分配的 pinned 内存地址 host 既可由 CPU 解引用, 也可直接作为 GPU kernel 的参数.
    // cudaPointerGetAttributes(attributes, ptr): 查询 ptr 的内存类型及关联设备等信息.
    // d 对应 cudaMalloc 分配的 device 内存, h 对应 cudaMallocHost 分配的 pinned host 内存.
    CUDA_CHECK(cudaPointerGetAttributes(&d, device));
    CUDA_CHECK(cudaPointerGetAttributes(&h, host));
    // h.hostPointer 和 h.devicePointer 均为 host, 同一个虚拟地址可引用 CPU DRAM 中的这块 pinned 内存.
    // d.devicePointer 为 device, d.hostPointer 为空, CUDA 识别出 device 指向 GPU 显存.
    // H20 实测的一组地址 (每次运行可能不同):
    // host=0x728c63400000, device=0x728c63600000.
    // h.hostPointer=h.devicePointer=0x728c63400000,
    // 同一个 host 指针直接传入 kernel 也能读写.
    verify::require(d.type == cudaMemoryTypeDevice && h.type == cudaMemoryTypeHost);
    *host = 42;
    // cudaMemcpy(dst, src, count, cudaMemcpyDefault) 通过指针所属地址空间推断传输方向.
    // dst=device, src=host, 自动选择 H2D, 设备内存中的 int 变成 42.
    CUDA_CHECK(cudaMemcpy(device, host, sizeof(int), cudaMemcpyDefault));
    *host = 0;
    // dst=host, src=device, 自动选择 D2H, 将 *host 从 0 恢复为 42.
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(int), cudaMemcpyDefault));
    verify::require(*host == 42);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFreeHost(host));
}
