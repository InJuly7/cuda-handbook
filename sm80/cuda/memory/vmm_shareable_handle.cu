/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_shareable_handle",
  "title": "Export and import a VMM handle",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cuMemExportToShareableHandle",
    "cuMemImportFromShareableHandle",
    "cuMemRetainAllocationHandle",
    "cuMemGetAllocationPropertiesFromHandle",
    "cuGetErrorString"
  ],
  "variants": [],
  "knowledge_points": [
    "A POSIX file descriptor imports the same physical allocation at a second virtual address; writes through either mapping are visible through the other."
  ],
  "prerequisites": [
    "sm80.cuda.memory.vmm_mapping"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/index.html"
  ],
  "driver_api": true,
  "may_skip": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cstdint>
#include <unistd.h>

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
__global__ void vmm_shareable_handle_kernel(int* p) { p[threadIdx.x] = threadIdx.x * 5 + 1; }
int main() {
    CUDA_DRIVER_CHECK(cuInit(0));
    const char* message = nullptr;
    CUDA_DRIVER_CHECK(cuGetErrorString(CUDA_ERROR_INVALID_VALUE, &message));
    verify::require(message && *message);
    CUDA_CHECK(cudaSetDevice(0));
    int supported = 0;
    CUDA_DRIVER_CHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, 0));
    if (!supported) {
        std::puts("SKIP: POSIX allocation handles unsupported");
        return 77;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    // requestedHandleTypes 声明分配可导出为 POSIX fd, 创建前检查对应设备属性.
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t size = 0;
    CUDA_DRIVER_CHECK(cuMemGetAllocationGranularity(&size, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUmemGenericAllocationHandle h, imported, retained;
    CUDA_DRIVER_CHECK(cuMemCreate(&h, size, &prop, 0));
    int fd = -1;
    // 导出 POSIX 文件描述符, 可重新导入为指向同一物理显存的另一个 handle.
    // export 的第一个参数是 fd 输出地址, handleType 指定 POSIX fd, flags 必须为 0.
    // import 将 fd 值转换为 void* 传入并返回新的 allocation handle, 导入之后可关闭 fd.
    CUDA_DRIVER_CHECK(cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    CUDA_DRIVER_CHECK(
        cuMemImportFromShareableHandle(&imported, reinterpret_cast<void*>(static_cast<intptr_t>(fd)), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    verify::require(close(fd) == 0);
    CUdeviceptr a = 0, b = 0;
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&a, size, 0, 0, 0));
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&b, size, 0, 0, 0));
    CUDA_DRIVER_CHECK(cuMemMap(a, size, 0, h, 0));
    CUDA_DRIVER_CHECK(cuMemMap(b, size, 0, imported, 0));
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUDA_DRIVER_CHECK(cuMemSetAccess(a, size, &access, 1));
    CUDA_DRIVER_CHECK(cuMemSetAccess(b, size, &access, 1));
    // cuMemRetainAllocationHandle(&handle, mappedPtr) 从映射地址获取物理分配的新 handle 引用.
    CUDA_DRIVER_CHECK(cuMemRetainAllocationHandle(&retained, reinterpret_cast<void*>(b)));
    CUmemAllocationProp actual{};
    CUDA_DRIVER_CHECK(cuMemGetAllocationPropertiesFromHandle(&actual, retained));
    verify::require(actual.location.id == 0);
    // a/b 是不同 VA 区间但映射到同一物理分配, 通过 a 写入后即可通过 b 读取相同数据.
    vmm_shareable_handle_kernel<<<1, 32>>>(reinterpret_cast<int*>(a));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int host[32]{};
    CUDA_CHECK(cudaMemcpy(host, reinterpret_cast<void*>(b), sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i * 5 + 1; });
    CUDA_DRIVER_CHECK(cuMemUnmap(a, size));
    CUDA_DRIVER_CHECK(cuMemUnmap(b, size));
    CUDA_DRIVER_CHECK(cuMemAddressFree(a, size));
    CUDA_DRIVER_CHECK(cuMemAddressFree(b, size));
    CUDA_DRIVER_CHECK(cuMemRelease(retained));
    CUDA_DRIVER_CHECK(cuMemRelease(imported));
    CUDA_DRIVER_CHECK(cuMemRelease(h));
}
