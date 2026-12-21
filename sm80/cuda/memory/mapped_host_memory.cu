/* demo-meta
{
  "id": "sm80.cuda.memory.mapped_host_memory",
  "title": "Mapped host memory",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaHostGetDevicePointer"
  ],
  "variants": [
    "cudaHostAllocMapped"
  ],
  "knowledge_points": [
    "A mapped pinned allocation is accessible through a device pointer; host reads after synchronization."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.pinned_host_alloc",
    "sm80.cuda.runtime.device_synchronize"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/",
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    506,
    507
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

__global__ void mapped_host_memory_kernel(int* p) {
    // p 是 GPU 可以使用的虚拟地址, 对应的物理内存仍位于 CPU DRAM 中.
    // p[threadIdx.x] += 1 的读取/计算/写回过程 (以 T0 为例):
    // 1. GPU 访存单元通过 PCIe 或 NVLink 读取 CPU 内存中的 p[0]=0, 数据进入 GPU 寄存器.
    // 2. GPU ALU 对寄存器中的 0 执行加法, 结果 1 保存在 GPU 寄存器中.
    // 3. GPU 访存单元通过同一互连链路将结果 1 写回 CPU 内存中的 p[0].
    // 数据流: CPU DRAM -> GPU 寄存器 -> GPU ALU -> GPU 寄存器 -> CPU DRAM.
    // T0 将 p[0] 从 0 改为 1, T31 将 p[31] 从 31 改为 32.
    p[threadIdx.x] += 1;
}
int main() {
    int *host = nullptr, *device = nullptr;
    // cudaHostAlloc(pHost, size, flags): 分配 128 字节的 pinned CPU 内存.
    // cudaHostAllocMapped 将这块内存映射到设备地址空间, 使 GPU 也能通过指针访问.
    CUDA_CHECK(cudaHostAlloc(&host, 32 * sizeof(int), cudaHostAllocMapped));
    // cudaHostGetDevicePointer(pDevice, pHost, flags): pDevice 接收 GPU 可使用的地址, flags 必须为 0.
    // host 是 CPU 虚拟地址, device 是 GPU 可使用的虚拟地址, 二者映射到同一块 CPU 物理内存.
    // 支持 UVA 时, cudaHostAllocMapped 分配的普通 pinned 内存具有相同的 host 和 device 虚拟地址.
    // 因此可以直接将 host 传入 kernel, 此处调用 cudaHostGetDevicePointer 是为了演示显式获取映射地址的 API.
    // 非 UVA 设备或使用 cudaHostAllocWriteCombined 等特殊内存分配时, CPU/GPU 地址可能不同,
    // 此时使用 cudaHostGetDevicePointer 获取 GPU 端可访问的地址.
    // CPU VA (host)   -> CPU address translation ------------------------+
    //                                                                     +--> CPU DRAM
    // GPU VA (device) -> GPU address translation -> PCIe/NVLink ----------+
    // CUDA 驱动建立 GPU 地址映射, GPU 可以直接访问 CPU 内存, 无需将整个数组复制到 GPU 显存.
    CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
    for (int i = 0; i < 32; ++i) host[i] = i;
    mapped_host_memory_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    // 等待 GPU 写入完成后 CPU 才读取 host 数组, 无需执行 D2H 拷贝.
    CUDA_CHECK(cudaDeviceSynchronize());
    verify::generated(host, 32, [&](int i) { return i + 1; });
    CUDA_CHECK(cudaFreeHost(host));  // device 只是映射地址, 释放原 host 分配即可.
}
