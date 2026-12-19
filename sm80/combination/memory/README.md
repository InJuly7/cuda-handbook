# Ampere / SM80 / combination / memory

已学习 0 / 4

- [ ] [Float maximum via CAS](atomic_max_float.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.atomic_max_float -->
  - CAS loop implements atomic maximum for finite floating-point values including negatives.
  - 先修 [atomic_cas](../../cuda/memory/atomic_cas.cu), [bitcast](../../cuda/numeric/bitcast.cu)
- [ ] [Coalesced tiled transpose](transpose_tiled.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.transpose_tiled -->
  - A padded shared tile changes row-major loads into row-major stores after transposition, including partial tiles.
  - 先修 [matmul_tiled](../matrix/matmul_tiled.cu)
- [ ] [Chunked constant-memory staging](constant_chunking.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.constant_chunking -->
  - The host repeatedly loads a bounded constant tile; each subsequent kernel adds its contribution to persistent output.
  - 先修 [constant_memory](../../cuda/memory/constant_memory.cu), [loop_fission](../algorithms/loop_fission.cu)
- [ ] [Array of structures and structure of arrays](aos_soa.cu) - `sm_80`  <!-- lesson: sm80.combination.memory.aos_soa -->
  - Separate field arrays permit contiguous loads of one field; conversion to SoA preserves every field value.
  - 先修 [float2_vector](../../cuda/numeric/float2_vector.cu), [transpose_tiled](transpose_tiled.cu)
