/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_physical",
  "title": "Create physical allocation handle",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cuMemCreate",
    "cuMemRelease"
  ],
  "variants": [
    "cuMemGetAllocationPropertiesFromHandle"
  ],
  "knowledge_points": [
    "cuMemCreate reserves physical device memory as a shareable handle. cuMemRelease frees the handle reference."
  ],
  "prerequisites": [
    "sm80.cuda.memory.vmm_reserve"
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
    CUmemGenericAllocationHandle handle{};
    // 按要求的分配粒度创建物理显存 handle, 映射需要另行执行.
    CUDA_DRIVER_CHECK(cuMemCreate(&handle, granularity, &prop, 0));
    CUmemAllocationProp actual{};
    CUDA_DRIVER_CHECK(cuMemGetAllocationPropertiesFromHandle(&actual, handle));
    verify::require(actual.location.type == CU_MEM_LOCATION_TYPE_DEVICE && actual.location.id == 0);
    CUDA_DRIVER_CHECK(cuMemRelease(handle));
}
