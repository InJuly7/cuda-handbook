/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_reserve",
  "title": "Reserve GPU virtual address space",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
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
    CUDA_DRIVER_CHECK(cuInit(0));
    CUDA_CHECK(cudaSetDevice(0));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t granularity = 0;
    CUDA_DRIVER_CHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    verify::require(granularity > 0);
    CUdeviceptr address = 0;
    // 预留一段满足对齐要求的虚拟地址, 此时尚未分配物理显存.
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&address, granularity, granularity, 0, 0));
    verify::require(address != 0 && address % granularity == 0);
    CUDA_DRIVER_CHECK(cuMemAddressFree(address, granularity));
}
