# Benchmarks and build validation

Run: 2026-12-29 UTC
Scope: ROCm HIP `lc0ex-hip` benchmark only; no CUDA backend benchmark results are included.

## Build-file validation

Commands were run from the repository root with `JOBS=8`. Script syntax checks for `build.sh`, `build-hip.sh`, and `bench_lc0ex.sh` all returned `rc=0`.

| Variant | Command | rc | Binary SHA-256 |
| --- | --- | ---: | --- |
| `rocm-only` | `BUILDDIR=builds/validate-rocm-20261229-024427 JOBS=8 ./build-hip.sh rocm-only release` | 0 | `d785b825733f36dbb6a6819f2b44f437c54fb2be9947ae9ce4813432f669d46d` |
| `hip-onnx` | `BUILDDIR=builds/validate-hip-onnx-20261229-024427 JOBS=8 ./build-hip.sh hip-onnx release` | 0 | `936f88a8486f1534a3ae8b33e7324fd8e13893b4e89afd269fc47e04b394e8e7` |
| `full` | `BUILDDIR=builds/validate-full-20261229-024427 JOBS=8 ./build-hip.sh full release` | 0 | `4389a284106899e1daba7fed1dd121be1a36367d2916808628ab18f2374050e6` |
| default | `./build.sh release` | 0 | `4f49369dbce93daba9d096b16d41a790f4c4ed966f85abc22a4fd46972bfac37` |

The default build reported `ninja: no work to do` because it was already up to date. The three `build-hip.sh` variants compiled and linked successfully. Toolchain observed: Meson `1.13.1`, GCC `16.2.1`, ROCm driver `7.4.0-6-cachyos`.

Build validation commands and hashes are recorded above.

## ROCm HIP `lc0ex-hip` benchmark

- Binary: `builds/validate-rocm-20261229-024427/lc0`
- Backend: `lc0ex-hip`
- Carrier: `release/artifacts/bt6_gfx1201_batch64_carrier.pb.gz`
- Ladder: `release/artifacts/bt6_gfx1201_ladder_hybrid.lc0ex`
- Options: `graph=linear`, `gpu=0`, `concurrency=1`, `--threads=1`
- Batches per size: `100`
- GPU: AMD Radeon AI PRO R9700, gfx1201, 32 GB, `HIP_VISIBLE_DEVICES=0`

| Batch | Mean nps | Mean ms | rc | Log |
| ---: | ---: | ---: | ---: | --- |
| 1 | 316 | 3.167 | 0 | `bench_results/20261229-015123/hip_batch1.log` |
| 2 | 531 | 3.77 | 0 | `bench_results/20261229-015123/hip_batch2.log` |
| 4 | 805 | 4.967 | 0 | `bench_results/20261229-015123/hip_batch4.log` |
| 8 | 1081 | 7.4 | 0 | `bench_results/20261229-015123/hip_batch8.log` |
| 16 | 1381 | 11.58 | 0 | `bench_results/20261229-015123/hip_batch16.log` |
| 32 | 1651 | 19.38 | 0 | `bench_results/20261229-015123/hip_batch32.log` |
| 64 | 1725 | 37.1 | 0 | `bench_results/20261229-015123/hip_batch64.log` |

All HIP runs returned `rc=0` and produced valid timed rows without OOM. These are `backendbench` mean samples/sec and mean milliseconds, not search nodes/sec.

### GPU state and contention

Before the sweep, ROCm reported GPU use `3%`, VRAM `90%`, sclk `780 MHz`, mclk `96 MHz`, fclk `2007 MHz`, dcefclk `219 MHz`, socclk `1280 MHz`, and PCIe `8.0 GT/s x4`. A pre-existing `maya-nemochonk` process (PID `129424`) retained `30922563584` bytes of VRAM and was still present after the sweep. After the sweep, ROCm reported GPU use `0%`, VRAM `90%`, and sclk `0 MHz`. These results were measured with that job present and are therefore contention-affected, not an isolated-GPU maximum.

Machine-readable results and GPU snapshots are in `bench_results/20261229-015123/results.json`, `gpu-before.txt`, and `gpu-after.txt`.

## Reproduce from the repository root

```bash
for size in 1 2 4 8 16 32 64; do
  HIP_VISIBLE_DEVICES=0 builds/validate-rocm-20261229-024427/lc0 backendbench \
    --weights=release/artifacts/bt6_gfx1201_batch64_carrier.pb.gz \
    --backend=lc0ex-hip \
    --backend-opts="lc0ex='release/artifacts/bt6_gfx1201_ladder_hybrid.lc0ex',graph=linear,gpu=0,concurrency=1" \
    --threads=1 --batches=100 \
    --start-batch-size="$size" --max-batch-size="$size" --batch-step=1
done
```
