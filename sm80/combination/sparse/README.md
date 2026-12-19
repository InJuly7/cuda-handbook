# Ampere / SM80 / combination / sparse

已学习 0 / 5

- [ ] [COO sparse matrix-vector multiply](spmv_coo.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_coo -->
  - Each nonzero produces a contribution; atomic addition combines nonzeros targeting the same row.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu)
- [ ] [CSR sparse matrix-vector multiply](spmv_csr.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_csr -->
  - CSR row offsets delimit contiguous nonzeros, so one lane accumulates one row and empty rows produce zero.
  - 先修 [spmv_coo](spmv_coo.cu), [thread_private](../../cuda/memory/thread_private.cu)
- [ ] [ELL sparse matrix-vector multiply](spmv_ell.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_ell -->
  - Column-major slot storage lets adjacent rows load adjacent entries; zero padding contributes nothing.
  - 先修 [spmv_csr](spmv_csr.cu), [transpose_tiled](../memory/transpose_tiled.cu)
- [ ] [Hybrid ELL-COO sparse multiply](spmv_hybrid.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_hybrid -->
  - A fixed ELL width handles common nonzeros; overflow COO entries accumulate separately after the first kernel.
  - 先修 [spmv_coo](spmv_coo.cu), [spmv_ell](spmv_ell.cu)
- [ ] [Jagged diagonal sparse multiply](spmv_jds.cu) - `sm_80`  <!-- lesson: sm80.combination.sparse.spmv_jds -->
  - Rows are sorted by nonzero count and packed by diagonal; the permutation restores the original output order.
  - 先修 [spmv_ell](spmv_ell.cu), [radix_sort](../sorting/radix_sort.cu)
