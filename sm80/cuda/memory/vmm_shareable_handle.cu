/* demo-meta
{
  "id": "sm80.cuda.memory.vmm_shareable_handle",
  "title": "Export and import a VMM handle",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cuMemExportToShareableHandle",
    "cuMemImportFromShareableHandle",
    "cuMemRetainAllocationHandle",
    "cuMemGetAllocationPropertiesFromHandle",
    "cuGetErrorString"
  ],
  "variants": [],
  "knowledge_points": [
    "A POSIX file descriptor imports the same physical allocation at a second virtual address; writes through either mapping are visible through the other.",
    "Retaining a mapped address returns the handle value used to map it and adds a reference that must be released."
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
    // cuGetErrorString 将指定错误码转换为可读的描述文本; 此处直接传入 CUDA_ERROR_INVALID_VALUE 测试查询接口.
    CUDA_DRIVER_CHECK(cuGetErrorString(CUDA_ERROR_INVALID_VALUE, &message));
    verify::require(message && *message);
    CUDA_CHECK(cudaSetDevice(0));
    int supported = 0;
    // 先查询 GPU 0 是否支持导出 POSIX 文件描述符类型的显存句柄, 不支持时以 77 表示跳过实验.
    CUDA_DRIVER_CHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, 0));
    if (!supported) {
        std::puts("SKIP: POSIX allocation handles unsupported");
        return 77;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    // prop 指定 GPU 0 的物理显存,
    // requestedHandleTypes 指定允许把此分配导出为 Linux 文件描述符 (fd).
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t size = 0;
    CUDA_DRIVER_CHECK(cuMemGetAllocationGranularity(&size, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUmemGenericAllocationHandle h, imported, retained;
    CUDA_DRIVER_CHECK(cuMemCreate(&h, size, &prop, 0));
    int fd = -1;
    // cuMemCreate 已创建一块物理显存, h 是它的 allocation handle (分配句柄).
    // cuMemExportToShareableHandle(&fd,h,handleType,flags) 从 h 导出可共享 fd, POSIX 类型要求 flags=0.
    // fd 是 OS 文件描述符, 可通过进程间机制传给其他进程; 本例就在同一个进程中重新导入.
    // cuMemImportFromShareableHandle(&imported,osHandle,handleType) 获取同一物理分配的新句柄引用.
    // POSIX fd 类型要求 osHandle 参数传入 fd 数值转换成的 void*, 因此先转为 intptr_t 再转为 void*.
    CUDA_DRIVER_CHECK(cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    CUDA_DRIVER_CHECK(
        cuMemImportFromShareableHandle(&imported, reinterpret_cast<void*>(static_cast<intptr_t>(fd)), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    // 导入完成后 imported 自己持有物理分配的引用,
    // 可以用 Linux close 关闭 fd.
    verify::require(close(fd) == 0);
    CUdeviceptr a = 0, b = 0;
    // 预留两段独立的虚拟地址, alignment=0 由驱动选择默认对齐, addr=0 由驱动选择起始地址.
    // 通过 h 和 imported 分别建立映射, 两个虚拟地址区间共同指向同一块物理显存.
    //  VA [a,a+size) -- h ---------+
    //                             +--> 同一物理分配 (size bytes)
    //  VA [b,b+size) -- imported --+
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&a, size, 0, 0, 0));
    CUDA_DRIVER_CHECK(cuMemAddressReserve(&b, size, 0, 0, 0));
    CUDA_DRIVER_CHECK(cuMemMap(a, size, 0, h, 0));
    CUDA_DRIVER_CHECK(cuMemMap(b, size, 0, imported, 0));
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // access.location 是 GPU 0, 分别授予两个 VA 区间读写权限, 映射地址才能用于 kernel 访问.
    CUDA_DRIVER_CHECK(cuMemSetAccess(a, size, &access, 1));
    CUDA_DRIVER_CHECK(cuMemSetAccess(b, size, &access, 1));
    // cuMemRetainAllocationHandle(&retained,mappedPtr) 根据已经映射的虚拟地址 b 获取物理分配的另一个句柄引用.
    // b 是用 imported 映射的, 因此 retained 的句柄数值与 imported 相同, 但新增了一份必须单独 release 的引用.
    CUDA_DRIVER_CHECK(cuMemRetainAllocationHandle(&retained, reinterpret_cast<void*>(b)));
    verify::require(retained == imported);
    CUmemAllocationProp actual{};
    CUDA_DRIVER_CHECK(cuMemGetAllocationPropertiesFromHandle(&actual, retained));
    verify::require(actual.location.id == 0);
    // kernel 通过 a 写入 [1,6,11,...,156], cudaDeviceSynchronize 等待 kernel 完成.
    // host 通过 b 执行 D2H, 若 b 与 a 指向同一物理显存, 读出的 32 个 int 就是刚才写入的结果.
    vmm_shareable_handle_kernel<<<1, 32>>>(reinterpret_cast<int*>(a));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int host[32]{};
    CUDA_CHECK(cudaMemcpy(host, reinterpret_cast<void*>(b), sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return i * 5 + 1; });
    // 回收资源: 先解除两个映射, 再归还两个 VA 区间, 最后释放 h, imported, retained 各自的引用.
    CUDA_DRIVER_CHECK(cuMemUnmap(a, size));
    CUDA_DRIVER_CHECK(cuMemUnmap(b, size));
    CUDA_DRIVER_CHECK(cuMemAddressFree(a, size));
    CUDA_DRIVER_CHECK(cuMemAddressFree(b, size));
    CUDA_DRIVER_CHECK(cuMemRelease(retained));
    CUDA_DRIVER_CHECK(cuMemRelease(imported));
    CUDA_DRIVER_CHECK(cuMemRelease(h));
}
