/* demo-meta
{
  "id": "sm80.cuda.runtime.peer_access_query",
  "title": "Peer-access capability",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceCanAccessPeer"
  ],
  "variants": [],
  "knowledge_points": [
    "Peer-access support is queried per device pair; single-device systems have no distinct pairs to query."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.get_device"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    508,
    478
  ]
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

int main() {
    int count = 0, original = 0;
    check(cudaGetDeviceCount(&count));
    check(cudaGetDevice(&original));
    verify::require(count > 0 && original >= 0 && original < count);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (i == j) continue;
            int supported = -1;
            check(cudaDeviceCanAccessPeer(&supported, i, j));
            verify::require(supported == 0 || supported == 1);
        }
    }
}
