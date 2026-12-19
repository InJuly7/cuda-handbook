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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cuda.h>
void driver_check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        std::fprintf(stderr, "%s\n", name ? name : "CUDA driver error");
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    driver_check(cuInit(0));
    check(cudaSetDevice(0));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t granularity = 0;
    driver_check(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUmemGenericAllocationHandle handle{};
    driver_check(cuMemCreate(&handle, granularity, &prop, 0));
    CUmemAllocationProp actual{};
    driver_check(cuMemGetAllocationPropertiesFromHandle(&actual, handle));
    verify::require(actual.location.type == CU_MEM_LOCATION_TYPE_DEVICE && actual.location.id == 0);
    driver_check(cuMemRelease(handle));
}
