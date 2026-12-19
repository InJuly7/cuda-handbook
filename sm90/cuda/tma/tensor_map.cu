/* demo-meta
{
  "id": "sm90.cuda.tma.tensor_map",
  "title": "Tensor map descriptor",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "tma",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cuTensorMapEncodeTiled"
  ],
  "variants": [],
  "knowledge_points": [
    "Driver API encodes a 2D tiled tensor with contiguous dimension first and byte strides for outer dimensions."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.malloc"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-driver-api/"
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

int main() {
    int* input = nullptr;
    check(cudaMalloc(&input, 64 * sizeof(int)));
    alignas(64) CUtensorMap map{};
    make_map(&map, input);
    static_assert(sizeof(CUtensorMap) == 128);
    check(cudaFree(input));
}
