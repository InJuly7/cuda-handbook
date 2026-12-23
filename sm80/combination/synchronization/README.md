# Ampere / SM80 / combination / synchronization

已学习 1 / 2

- [x] [Last-arriving CTA reduction](last_cta_reduce.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.combination.synchronization.last_cta_reduce -->
  - Each CTA publishes one partial and atomically increments a counter; the last CTA combines all disjoint partial results.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu), [threadfence](../../cuda/synchronization/threadfence.cu)
- [ ] [Lamport negative-zero sentinel](lamport_sentinel.cu) - `sm_80`  <!-- lesson: sm80.combination.synchronization.lamport_sentinel -->
  - The producer sanitizes negative zero in valid payloads and publishes a vector; a consumer tests raw sentinels before reducing.
  - 先修 [ld_global_volatile](../../ptx/memory/ld_global_volatile.cu), [bitcast](../../cuda/numeric/bitcast.cu)
