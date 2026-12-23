# Ampere / SM80 / ptx / numeric

已学习 8 / 8

- [x] [Bitwise register move](mov_b32.cu) - `sm_80` 12-21 10:56 <!-- lesson: sm80.ptx.numeric.mov_b32 -->
  - mov.b32 preserves an exact bit pattern.
  - 先修 [laneid](../execution/laneid.cu)
- [x] [ex2.approx.ftz.f32](ex2_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.ex2_approx -->
  - The approximate FTZ instruction agrees with a host reference on normal floating-point inputs.
  - 先修 [bitcast](../../cuda/numeric/bitcast.cu)
- [x] [lg2.approx.ftz.f32](lg2_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.lg2_approx -->
  - The approximate FTZ instruction agrees with a host reference on normal floating-point inputs.
  - 先修 [bitcast](../../cuda/numeric/bitcast.cu)
- [x] [rcp.approx.ftz.f32](rcp_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.rcp_approx -->
  - The approximate FTZ instruction agrees with a host reference on normal floating-point inputs.
  - 先修 [bitcast](../../cuda/numeric/bitcast.cu)
- [x] [sqrt.approx.ftz.f32](sqrt_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.sqrt_approx -->
  - The approximate FTZ instruction agrees with a host reference on normal floating-point inputs.
  - 先修 [bitcast](../../cuda/numeric/bitcast.cu)
- [x] [rsqrt.approx.ftz.f32](rsqrt_approx.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.numeric.rsqrt_approx -->
  - The approximate FTZ instruction agrees with a host reference on normal floating-point inputs.
  - 先修 [bitcast](../../cuda/numeric/bitcast.cu)
- [x] [PTX predicate selection](selp.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.numeric.selp -->
  - setp creates a predicate and selp chooses between two distinct register values without branching.
  - 先修 [mov_b32](mov_b32.cu)
- [x] [PTX zero-extension conversion](cvt_u64_u32.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.numeric.cvt_u64_u32 -->
  - cvt.u64.u32 preserves the unsigned low 32 bits and clears the upper bits.
  - 先修 [mov_b32](mov_b32.cu)
