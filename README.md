# VLLM-SM75-lepoulet

This branch is [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive)
(by github.com/weicj, based on upstream [vLLM](https://github.com/vllm-project/vllm))
plus the patches listed below.

For the project itself (models, profiles, build options), read
[weicj's README](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.8/README.md).

- **Based on:** weicj v0.3.8 (`501f8c9`), vLLM 0.34.0.
- **Hardware used for every number below:** 2 × Tesla T10 16 GiB (SM75), PCIe 3.0 x8 each,
  PHB topology, TP2, power limit 110 W. Not tested on 2080 Ti.
- **Model:** Muse Glimmer 1.5 30B INT4 with its DFlash2 assistant, 7 draft tokens.
- **Status:** used daily on this setup. Experimental anywhere else.

Full diff against weicj: [compare](https://github.com/weicj/vLLM-2080Ti-Definitive/compare/v0.3.8...lepoulet1:VLLM-SM75-lepoulet:sm75-lepoulet)

## Build and run

```bash
docker pull ghcr.io/weicj/vllm-2080ti-definitive:v0.3.8     # weicj's image, unchanged
docker build -f docker/sm75/Dockerfile.lepoulet \
  --build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.8 -t <new tag> .

VLLM_DOCKER_IMAGE=<new tag> ./launcher.sh \
  --model-dir <Muse-Glimmer-1.5-30B-INT4> \
  --profile muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env \
  --mode fast --gpu-devices 0,1 --tp-size 2 \
  --set PREFIX_CACHE_RETENTION_INTERVAL=17920 --set PREFIX_CACHE_NEXT_TURN_RETENTION=1 \
  --set VLLM_DFLASH_PREP_SEQ_LENS=1 \
  --set PREFILL_SCHEDULE_INTERVAL=1 --set SPECULATIVE_DRAFT_SAMPLE_METHOD=probabilistic
```

The three `PREFIX_CACHE_*` / `VLLM_DFLASH_PREP_SEQ_LENS` settings turn on weicj's versions of
patches 01 and 02 (see [patch history](#patch-history)); they are off by default in weicj v0.3.8.

To leave a patch out of the image, comment its line in `docker/sm75/lepoulet/series`.
To turn it off at run time, set its switch to 0.

## Patches

| # | Patch | What it does | Gain | Switch | Added |
| --- | --- | --- | --- | --- | --- |
| 03 | DFlash: split the non-causal draft attention into segments | 3D Triton path for the bidirectional DFlash attention | decode −1.9 ms per step | `MUSE_ATTN_SEGMENTS=0` | 2026-12-27 |
| 04 | TP2: direct small all-reduce between two cards without NVLink | shared-buffer sum for small tensors, TP2 only | decode −0.5 ms per step | `MUSE_ECHANGE=0` | 2026-12-27 |

### More details

- **03** — DFlash verifies its 7 draft tokens with a bidirectional (non-causal) attention.
  weicj runs it on the 2D Triton path; this patch splits long contexts into 32 segments
  (3D path), so the GPU stays busy at 40K+ tokens. Code comments in the patch are in French.
- **04** — On two cards without NVLink, small all-reduces (decode-sized tensors) go through a
  shared buffer and a small CUDA kernel instead of NCCL. Larger tensors keep NCCL.

## Measurements (28/12/2026, weicj v0.3.8)

- **A** = weicj v0.3.8 as published, on my hardware
- **B** = this branch, same hardware
- profile for both: `int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K` (automatic KV), same settings
- hardware for both: 2 × T10 capped at 110 W, PCIe 3.0 x8 each, PHB topology

### weicj launcher benchmark

- prefill / decode, tok/s
- all draft tokens are accepted

| Test | A | B | Prefill gain | Decode gain |
| --- | ---: | ---: | ---: | ---: |
| 1 × 4K/128 | 2107 / 199 | 2102 / 211 | ×1.00 | ×1.06 |
| 1 × 32K/512 | 1832 / 200 | 1818 / 212 | ×0.99 | ×1.06 |
| 2 × 4K/128 | 1354 / – | 1353 / – | ×1.00 | – ¹ |
| 2 × 32K/512 | 1343 / 311 | 1348 / 322 | ×1.00 | ×1.03 |
| 1 × 100K/512 | 1423 / 195 | 1424 / 207 | ×1.00 | ×1.06 |

¹ The two requests did not decode at the same time (the first one finished during the second
one's prefill), so there is no parallel decode speed to measure.

### 85 real agent requests (replay)

- recorded from a Muse Code agent (reasoning xhigh) on 3 SWE-Atlas QnA tasks, then replayed
- context per request: 84K on average, median 75K, up to 146K
- from the prefix cache: 95 %
- new prefill per request: a few thousand tokens
- decoded per request: a few hundred tokens

| | A | B | Gain |
| --- | ---: | ---: | ---: |
| Prefill | 1197 tok/s | 1196 tok/s | ×1.00 |
| Per decode step | 42.7 ms | 40.3 ms | −5.6 % |

### 3 SWE-Atlas QnA tasks (live)

- OpenCode agent
- context per request: 50K to 80K on average, up to about 145K
- from the prefix cache: 94 to 96 %

| | A | B |
| --- | ---: | ---: |
| Answers | 3/3 | 3/3 |

## Release history

| Release | Date | Based on | Patches |
| --- | --- | --- | --- |
| v0.3.8-lepoulet.1 | 2026-12-28 | weicj v0.3.8 | 03, 04 |
| v0.3.7-post3-lepoulet.1 | 2026-12-27 | weicj v0.3.7-post3 | 01 to 07 |
| v0.3.7-post2-lepoulet.1 | 2026-12-27 | weicj v0.3.7-post2 | 01 to 07 |

## Patch history

| # | Patch | What it did | Gain | Status |
| --- | --- | --- | --- | --- |
| — | launcher: optional MUSE_PREFIX_RETENTION | passed `--prefix-cache-retention-interval` for Muse Glimmer | needed by 01 | merged into weicj v0.3.8 as `PREFIX_CACHE_RETENTION_INTERVAL` |
| — | profiles: Muse Glimmer INT4 with FP8 KV, 2 × 262K | FP8 KV instead of INT4 group32 | decode step 151 → 40 ms with all patches (v0.3.7-post2) | merged into weicj v0.3.8 (`int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K`, automatic KV) |
| 01 | Muse: keep the sliding-window cache of the last reply | sliding-window blocks survive until the next agent turn | 21 % fewer uncached prefill tokens | merged into weicj v0.3.8, opt-in: `PREFIX_CACHE_NEXT_TURN_RETENTION=1` |
| 02 | DFlash: prepare the next step while the draft model runs | reads request lengths right after verification | decode −3.0 ms per step | merged into weicj v0.3.8, opt-in: `VLLM_DFLASH_PREP_SEQ_LENS=1` |
| 05 | Muse INT4: fuse the fractional correction into Humming | INT8 offsets applied in the GEMM epilogue | decode −0.5 ms per step | obsolete since weicj v0.3.8: INT4 runs on weicj's W4A8 kernel, Humming is only the fallback (no measurable gain left) |
| 06 | Muse INT4: Humming tile sizes for 8 and 16 rows | tiles measured on T10 | decode −2.8 ms per step | obsolete since weicj v0.3.8, same reason as 05 |
| 07 | FlashInfer: 64-row Q tiles for 8-token FP8 decode | two blocks per SM instead of one | decode −0.4 ms per step | merged into weicj v0.3.8 (`MuseTileQ`) |
