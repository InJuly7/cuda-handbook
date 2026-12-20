/* demo-meta
{
  "id": "sm80.cuda.warp.reduce_add_sync",
  "title": "reduce add sync",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "warp",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "__reduce_add_sync"
  ],
  "variants": [],
  "knowledge_points": [
    "SM80 warp integer reduction sums input array elements from all participating lanes and returns the same sum to each lane."
  ],
  "prerequisites": [
    "sm80.cuda.warp.active_mask"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

__global__ void reduce_add_sync_kernel(const unsigned* in, unsigned* out) {
    // __reduce_add_sync(mask, value) 对 warp 内参与 lane 的整数值求和 (SM80 起支持).
    // mask: 参与归约的 lane 掩码, 0xffffffff 表示全部 32 个 lane.
    // mask 中每一位对应一个 lane, 被选中且未退出的 lane 必须以相同 mask 参与调用.
    // value: 当前 lane 提供的 int 或 unsigned int 值, 本例从 in[threadIdx.x] 读取.
    // 返回值是所有参与 lane 的整数和, 本例为 0 + 1 + ... + 31 = 496.
    // 可直接用于 warp 内的整数求和归约.
    out[threadIdx.x] = __reduce_add_sync(0xffffffff, in[threadIdx.x]);
}

int main() {
    unsigned in[32]{}, out[32]{};
    unsigned *device_in = nullptr, *device_out = nullptr;
    // 初始化输入数组, 每个元素对应一个 lane, 之后可修改输入以验证其他整数和.
    for (unsigned i = 0; i < 32; ++i) in[i] = i;
    unsigned expected = 0;
    for (unsigned value : in) expected += value;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(in)));
    CUDA_CHECK(cudaMalloc(&device_out, sizeof(out)));
    CUDA_CHECK(cudaMemcpy(device_in, in, sizeof(in), cudaMemcpyHostToDevice));

    reduce_add_sync_kernel<<<1, 32>>>(device_in, device_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost));
    // 每个参与 lane 都得到相同的总和.
    verify::all_equal(out, expected);
    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(device_out));
}
