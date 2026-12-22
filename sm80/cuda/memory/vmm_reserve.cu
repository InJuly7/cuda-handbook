/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_reserve",
  "title": "Reserve GPU virtual address space",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cuMemAddressReserve",
    "cuMemAddressFree"
  ],
  "variants": [
    "cuMemGetAllocationGranularity"
  ],
  "knowledge_points": [
    "Virtual address reservation alone creates an address range, without attaching a physical allocation. Release the range with cuMemAddressFree."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.unified_addressing"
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

int main() {
    // cuInit(unsigned int Flags) 初始化当前进程的 CUDA Driver API, 使用 cuMem* 等接口前先调用它.
    // Flags 目前必须为 0. GPU 编号由下面的 cudaSetDevice(0) 指定.
    CUDA_DRIVER_CHECK(cuInit(0));
    CUDA_CHECK(cudaSetDevice(0));
    // CUmemAllocationProp 描述将来要分配的显存类型及位置, 此处用于查询分配单位.
    // PINNED 指固定位置的物理内存分配,
    // location=DEVICE,
    // id=0 表示 GPU 0 的显存.
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t granularity = 0;
    // 查询该类显存分配的最小粒度 (字节), 例如返回 65536 就表示最小单位为 64 KiB.
    CUDA_DRIVER_CHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    verify::require(granularity > 0);
    CUdeviceptr address = 0;
    // cuMemAddressReserve(&address, size, alignment, addr, flags)
    // size=granularity 字节,
    // alignment=granularity 要求起始地址按粒度对齐.
    // addr=0 让驱动决定起始地址,
    // flags=0 为保留参数, 结果通过 &address 返回.
    // 预留结果: [address, address+granularity), 目前只有虚拟地址范围, 尚无物理显存支撑.
    // 这段地址需经过 cuMemMap 和 cuMemSetAccess 才能被 kernel 访问.
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&address, granularity, granularity, 0, 0));
    verify::require(address != 0 && address % granularity == 0);
    // 释放整个预留区间, 参数使用当初的起始地址和 size.
    CUDA_DRIVER_CHECK(cuMemAddressFree(address, granularity));
}
