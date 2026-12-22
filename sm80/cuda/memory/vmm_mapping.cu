/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_mapping",
  "title": "Map physical memory into a virtual range",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cuMemMap",
    "cuMemSetAccess",
    "cuMemUnmap"
  ],
  "variants": [],
  "knowledge_points": [
    "Map a physical handle into reserved virtual memory, grant read-write access, use it in a kernel, then unmap and release all resources."
  ],
  "prerequisites": [
    "sm80.cuda.memory.vmm_reserve",
    "sm80.cuda.memory.vmm_physical"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html"
  ],
  "pmpp_pdf_pages": [
    510
  ],
  "driver_api": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define CUDA_DRIVER_CHECK(call)                                                                                    \
    do {                                                                                                           \
        CUresult err = (call);                                                                                     \
        if (err != CUDA_SUCCESS) {                                                                                 \
            const char* name = nullptr;                                                                            \
            cuGetErrorName(err, &name);                                                                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n", __FILE__, __LINE__, name ? name : "unknown"); \
            std::exit(EXIT_FAILURE);                                                                               \
        }                                                                                                          \
    } while (0)

__global__ void vmm_mapping_kernel(int* p) { p[threadIdx.x] = threadIdx.x + 1; }
int main() {
    CUDA_DRIVER_CHECK(cuInit(0));
    CUDA_CHECK(cudaSetDevice(0));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t bytes = 0;
    CUDA_DRIVER_CHECK(cuMemGetAllocationGranularity(&bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle{};
    // 为一个分配单位预留虚拟地址, 另行创建同样大小的物理显存.
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&address, bytes, bytes, 0, 0));
    CUDA_DRIVER_CHECK(cuMemCreate(&handle, bytes, &prop, 0));
    // cuMemMap 将 cuMemCreate 创建的物理显存绑定到 cuMemAddressReserve 预留的虚拟地址区间.
    // CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags);
    // ptr:    预留的虚拟地址起点, 此处为 address.
    // size:   映射长度 (字节), 此处为 bytes, ptr 和 size 均须满足最小分配粒度对齐.
    // offset: 物理分配内部起始偏移 (字节), 目前必须为 0.
    // handle: 物理显存分配的句柄, 来自 cuMemCreate.
    // flags:  保留参数, 目前必须为 0.
    // 映射结果: [address, address+bytes) -> handle 对应物理显存 [0, bytes).
    // 例如 address=0x100000, bytes=65536, 虚拟地址 0x100004 对应物理分配起点之后 4 字节的位置.
    CUDA_DRIVER_CHECK(cuMemMap(address, bytes, 0, handle, 0));
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // 映射完成后还需设置访问权限. access.location 指定 GPU 0, READWRITE 允许其读写.
    // cuMemSetAccess(address, bytes, &access, 1) 的 count=1 表示描述符数组只有一项.
    CUDA_DRIVER_CHECK(cuMemSetAccess(address, bytes, &access, 1));
    // 现在 address 可以作为 GPU 指针使用, T0..T31 将 1..32 写入 p[0..31].
    int *p = reinterpret_cast<int*>(address), host[32]{};
    vmm_mapping_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    // kernel 和 memcpy 完成后, 依次取消地址映射, 释放物理分配引用, 归还虚拟地址区间.
    CUDA_DRIVER_CHECK(cuMemUnmap(address, bytes));
    CUDA_DRIVER_CHECK(cuMemRelease(handle));
    CUDA_DRIVER_CHECK(cuMemAddressFree(address, bytes));
}
