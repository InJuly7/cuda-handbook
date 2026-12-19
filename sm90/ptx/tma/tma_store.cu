/* demo-meta
{
  "id": "sm90.ptx.tma.tma_store",
  "title": "Tensor map store",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"
  ],
  "variants": [
    "cp.async.bulk.wait_group.read"
  ],
  "knowledge_points": [
    "TMA writes shared tiles to a two-dimensional global tensor; bulk group wait completes the store.",
    "Waiting on reads permits safe reuse of the source shared buffer; a full wait completes destination writes."
  ],
  "prerequisites": [
    "sm90.ptx.tma.tma_load",
    "sm90.ptx.async.bulk_store"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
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
void make_map(CUtensorMap* map, int* base) {
    uint64_t dims[2] = {16, 4}, stride[1] = {64};
    uint32_t box[2] = {16, 4}, steps[2] = {1, 1};
    CUresult status = cuTensorMapEncodeTiled(map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             base,
                                             dims,
                                             stride,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    verify::require(status == CUDA_SUCCESS);
}

__global__ void tma_store_kernel(const __grid_constant__ CUtensorMap map, const int* input) {
    __shared__ __align__(128) int s[64];
    for (int i = threadIdx.x; i < 64; i += 32) s[i] = input[i];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(s));
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %1}], [%2];" ::"l"(&map), "r"(0), "r"(addr) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
}

int main() {
    int source[64], result[64]{};
    for (int i = 0; i < 64; ++i) source[i] = i * 3 + 1;
    int *input = nullptr, *output = nullptr;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    alignas(64) CUtensorMap map{};
    make_map(&map, output);
    tma_store_kernel<<<1, 32>>>(map, input);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    verify::equal(result, source);
    check(cudaFree(input));
    check(cudaFree(output));
}
