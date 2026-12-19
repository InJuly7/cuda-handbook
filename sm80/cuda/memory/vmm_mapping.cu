/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_mapping",
  "title": "Map physical memory into a virtual range",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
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

__global__ void vmm_mapping_kernel(int* p) { p[threadIdx.x] = threadIdx.x + 1; }
int main() {
    driver_check(cuInit(0));
    check(cudaSetDevice(0));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t bytes = 0;
    driver_check(cuMemGetAllocationGranularity(&bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle{};
    driver_check(cuMemAddressReserve(&address, bytes, bytes, 0, 0));
    driver_check(cuMemCreate(&handle, bytes, &prop, 0));
    driver_check(cuMemMap(address, bytes, 0, handle, 0));
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    driver_check(cuMemSetAccess(address, bytes, &access, 1));
    int *p = reinterpret_cast<int*>(address), host[32]{};
    vmm_mapping_kernel<<<1, 32>>>(p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    driver_check(cuMemUnmap(address, bytes));
    driver_check(cuMemRelease(handle));
    driver_check(cuMemAddressFree(address, bytes));
}
