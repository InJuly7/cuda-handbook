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
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&address, bytes, bytes, 0, 0));
    CUDA_DRIVER_CHECK(cuMemCreate(&handle, bytes, &prop, 0));
    // 将物理显存映射到预留的虚拟地址区间.
    CUDA_DRIVER_CHECK(cuMemMap(address, bytes, 0, handle, 0));
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // 在 kernel 使用映射地址前, 为当前 device 设置读写权限.
    CUDA_DRIVER_CHECK(cuMemSetAccess(address, bytes, &access, 1));
    int *p = reinterpret_cast<int*>(address), host[32]{};
    vmm_mapping_kernel<<<1, 32>>>(p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 1; });
    CUDA_DRIVER_CHECK(cuMemUnmap(address, bytes));
    CUDA_DRIVER_CHECK(cuMemRelease(handle));
    CUDA_DRIVER_CHECK(cuMemAddressFree(address, bytes));
}
