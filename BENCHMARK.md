# lc0ex-hip vs lc0ex-cuda benchmark

Run: 2026-12-26 17:15 UTC (`bench_results/20261226-181437/`)

## Setup

Both backends run the same carrier, the same batch sizes, `--threads=1`
and `concurrency=1`. Numbers are `backendbench` inference samples/sec
(warmup excluded; not search nodes/sec).

| Backend | Binary | Ladder | GPU |
| --- | --- | --- | --- |
| lc0ex-hip | `release/lc0` | `release/artifacts/bt6_gfx1201_ladder_hybrid.lc0ex` (`graph=linear`) | AMD Radeon AI PRO R9700, gfx1201, 32 GB (`HIP_VISIBLE_DEVICES=0`) |
| lc0ex-cuda | `../lc0-BT6-native/build/release/lc0` | `../lczero-triton/work/art/bt6_fp16_sm120_noerr_batch64.lc0ex` (`graph=auto`, default) | NVIDIA GeForce RTX 5070 Ti, sm120, 16 GB (`CUDA_VISIBLE_DEVICES=0`) |

Carrier (shared): `release/artifacts/bt6_gfx1201_batch64_carrier.pb.gz`.
`--batches=100` per size.

## Results

| Batch | CUDA nps | CUDA ms | HIP nps | HIP ms | CUDA/HIP nps | Faster |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 35 | 28.61 | 309 | 3.233 | 0.113 | hip |
| 2 | 70 | 28.47 | 531 | 3.766 | 0.132 | hip |
| 4 | 135 | 29.71 | 820 | 4.88 | 0.165 | hip |
| 8 | 269 | 29.72 | 1083 | 7.385 | 0.248 | hip |
| 16 | 555 | 28.84 | 1391 | 11.5 | 0.399 | hip |
| 32 | 1077 | 29.71 | 1659 | 19.29 | 0.649 | hip |
| 64 | 2151 | 29.76 | 1727 | 37.06 | 1.246 | cuda |

## Notes

- HIP is faster at batch sizes 1–32 (up to 8.8× at batch 1); CUDA is
  faster at batch 64 (1.246×).
- CUDA mean time stays roughly flat (~29 ms) across batch sizes 1–64,
  while HIP mean time grows with batch size; the crossover is driven by
  CUDA launch overhead at small batches.

## Reproduce

```bash
./bench_lc0ex.sh
```

Raw per-run logs and the machine-generated summary are in
`bench_results/20261226-181437/` (`summary.md` plus one log per
backend and batch size). Override with `BATCHES=200 SIZES="1 8 16 32 64" ./bench_lc0ex.sh`.
