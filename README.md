# lc0ex-hip gfx1201 release

This branch adds the `lc0ex-hip` backend for BT6 NNs on AMD gfx_1201 (RDNA4)
GPUs, based on `mooskagh/lc0` `lc0ex-runtime` at `803a0517` with AMD proto
enums (`VENDOR_AMD = 2`, `FORMAT_AMDGPU = 2`). PR: https://github.com/mooskagh/lc0/pull/6

## Quick start

Requires an AMD gfx1201 GPU, ROCm, and fp16 weights. The carrier is required.

Download the `gfx1201-pre` release assets into a `release/` directory:

```bash
gh release download gfx1201-pre --repo hadynthepadawan/lc0 --dir release
# or, with curl, unpack the four assets (lc0, carrier, ladder, SHA256SUMS)
```

Then, from the repository root:

```bash
cd release
./verify.sh
./run_gfx1201.sh
```

Set `GPU` to choose another device (default `0`).

Set `GPU` to choose another device (default `0`).

## Direct launch

```bash
# Run lc0ex-HIP for BT6 NNs.
cd release
./lc0 \
  --backend=lc0ex-hip \
  --weights=artifacts/bt6_gfx1201_batch64_carrier.pb.gz \
  --backend-opts='lc0ex=artifacts/bt6_gfx1201_ladder_hybrid.lc0ex,graph=linear,gpu=0,concurrency=1'
```

Verified with and without `HIP_VISIBLE_DEVICES`, using a one-batch backend
benchmark and a preload/quit smoke test. `lc0ex-hip-net` is the legacy/demux
variant and also passed the same test.

## Build from source

```bash
./build-hip.sh rocm-only release
```

The build produces `build/hip-rocm-only-release/lc0` (ROCm-only, `-Dlc0ex-hip=true`).
The carrier and hybrid ladder are runtime inputs, not built by `build-hip.sh`;
rebuild them from a lab ONNX export with `release/scripts/build_artifacts.sh`
(see `release/BUILD.md` in the release bundle).

## Files

- `lc0`: ROCm-only release binary.
- `artifacts/bt6_gfx1201_ladder_hybrid.lc0ex`: gfx1201 ladder.
- `artifacts/bt6_gfx1201_batch64_carrier.pb.gz`: required weights.
- `run_gfx1201.sh`, `verify.sh`: launcher and checksum/GPU check.
- `builder/`, `scripts/build_artifacts.sh`: self-contained artifact rebuild.
- `BUILD.md`: rebuild instructions.

Ship the carrier and ladder as separate release assets, not in source history.
Exact filenames and hashes are in `SHA256SUMS`.

## Troubleshooting

- Only gfx1201, fp16, `graph=linear`, and `concurrency=1` are validated.
- Vendor mismatch: wrong backend or GPU.
- Architecture mismatch: artifact was built for another GPU.
- Fingerprint mismatch: carrier and ladder are from different exports.
- Missing buffers: carrier is incomplete or from another net.

## Checksums

```bash
cd release
sha256sum -c SHA256SUMS
```
