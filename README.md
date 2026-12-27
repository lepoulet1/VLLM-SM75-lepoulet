# VLLM-SM75-lepoulet

This branch is [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive)
(by github.com/weicj, based on upstream [vLLM](https://github.com/vllm-project/vllm))
plus the changes listed below.

For the project itself (models, profiles, build options), read
[weicj's README](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7-post3/README.md).

- **Based on:** v0.3.7-post3 (`fb4c151`), vLLM 0.34.0.
- **Hardware used for every number below:** 2 × Tesla T10 16 GiB (SM75), PCIe 3.0 x8,
  TP2, power limit 110 W. Not tested on 2080 Ti.
- **Model:** Muse Glimmer 1.5 30B INT4 (W4A8) with its DFlash2 assistant, 7 draft tokens.
- **Status:** used daily on this setup. Experimental anywhere else.

Full diff against weicj: [compare](https://github.com/weicj/vLLM-2080Ti-Definitive/compare/v0.3.7-post3...lepoulet1:VLLM-SM75-lepoulet:sm75-lepoulet)

## Build and run

```bash
./build.sh                                   # weicj's default image, unchanged
docker build -f docker/sm75/Dockerfile.lepoulet \
  --build-arg BASE_IMAGE=<default image tag> -t <new tag> .

MUSE_PREFIX_RETENTION=17920 VLLM_DOCKER_IMAGE=<new tag> ./launcher.sh \
  --model-dir <Muse-Glimmer-1.5-30B-INT4> \
  --profile 2xT10/muse15-30b/int4/dflash2-fp8kv-2x262K-b1024-text-image.env \
  --mode fast --gpu-devices 0,1 --tp-size 2 \
  --set PREFILL_SCHEDULE_INTERVAL=1 --set SPECULATIVE_DRAFT_SAMPLE_METHOD=probabilistic
```

To leave a code change out of the image, comment its line in
`docker/sm75/lepoulet/series`. To turn it off at run time, set its switch to 0.

## Changes

| Commit | What it does | Gain per decode step | Switch | Added |
| --- | --- | ---: | --- | --- |
| launcher: optional MUSE_PREFIX_RETENTION | passes `--prefix-cache-retention-interval` for Muse Glimmer | needed by the next-turn cache | unset = off | 2026-12-27 |
| profiles: Muse Glimmer INT4 with FP8 KV, 2 × 262K | FP8 KV instead of INT4 group32 | **151 → 40 ms with all changes** (see below) | use another profile | 2026-12-27 |
| Muse: keep the sliding-window cache of the last reply | sliding-window blocks survive until the next agent turn | prefix cache hit 95.2 → 96.2 %, so 21 % fewer uncached prefill tokens | leave the patch out | 2026-12-27 |
| DFlash: prepare the next step while the draft model runs | reads request lengths right after verification | −3.0 ms | `MUSE_PREPARATION_AVANCE=0` | 2026-12-27 |
| DFlash: split the non-causal draft attention into segments | 3D Triton path for the bidirectional DFlash attention | −1.3 ms | `MUSE_ATTN_SEGMENTS=0` | 2026-12-27 |
| TP2: direct small all-reduce between two cards | shared-buffer sum for small tensors, TP2 only | −0.45 ms | `MUSE_ECHANGE=0` | 2026-12-27 |
| Muse INT4: fuse the fractional correction into Humming | INT8 offsets applied in the GEMM epilogue, decode only | −0.5 ms | `MUSE_FUSION=0` | 2026-12-27 |
| Muse INT4: Humming tile sizes for 8 and 16 rows | tiles measured on T10 instead of the 16-row default | −2.8 ms | `MUSE_REGLAGES=0` | 2026-12-27 |
| FlashInfer: 64-row Q tiles for 8-token FP8 decode | two blocks per SM instead of one | −0.4 ms | leave the patch out | 2026-12-27 |

Per-change gains: hot runs at 40K to 90K context, except "prepare the next step"
(85 real requests). A decode step verifies the 7 draft tokens and writes several
tokens at once, so ms per step and ms per token differ. Code comments inside the
patches are in French.

## Measurements (23/12/2026, on v0.3.7-post2, one launch per version)

**A** = weicj post2 as published, run on my hardware (2 × T10 at 110 W, PCIe 3.0 x8 each,
PHB topology), INT4 KV, 2 × 360K · **C** = this branch, same hardware.

**85 real agent requests** (timings reported by vLLM). Recorded from a Muse Code
agent (reasoning xhigh) answering 3 SWE-Atlas QnA tasks, then replayed. Per request:
context 84K on average (median 75K, max 146K), 95.3 % of it from the prefix cache,
4.0K new prefill tokens (median 1.8K), 568 decoded tokens (median 220, max 5,041).

| | A | C | Gain |
| --- | ---: | ---: | ---: |
| Decode | 21.1 tok/s | 88.9 tok/s | ×4.21 |
| Prefill | 176 tok/s | 790 tok/s | ×4.49 |
| Per decode step | 151.4 ms | 40.3 ms | −73 % |
| Per token | 47.4 ms | 11.2 ms | −76 % |
| DFlash acceptance | 31.4 % | 36.9 % | +5.5 pts |

**weicj launcher benchmark** (prefill / decode, tok/s). Synthetic prompts: input
size / output size per request.

| Test | A | C | Prefill gain | Decode gain |
| --- | ---: | ---: | ---: | ---: |
| 1 × 4K/128 | 1032 / 150 | 1045 / 211 | ×1.01 | ×1.41 |
| 1 × 32K/512 | 962 / 95 | 968 / 210 | ×1.01 | ×2.21 |
| 2 × 4K/128 | 924 / 251 | 1004 / 328 | ×1.09 | ×1.31 |
| 2 × 32K/512 | 846 / 137 | 967 / 342 | ×1.14 | ×2.50 |
| 1 × 100K/512 | 238 / 51 | 856 / 205 | ×3.60 | ×4.02 |

With two requests, decode tok/s is the total of both.

**OpenCode on 3 SWE-Atlas QnA tasks** (one run each). Each task is a question about
a real codebase (Scapy, kitty, maddy) that the agent answers by exploring it.

- Run C: 98 requests
- Context per request: 60K on average, 123K at most
- Prefix cache: 96.0 %
- Per request on average: 2.4K new prefill tokens, 639 decoded tokens

| | A | C | Gain |
| --- | ---: | ---: | ---: |
| Decode | 24.5 tok/s | 86.2 tok/s | ×3.52 |
| Prefill | 247 tok/s | 766 tok/s | ×3.10 |
| Per token | 40.8 ms | 11.6 ms | −72 % |
| DFlash acceptance | 32.1 % | 35.4 % | +3.3 pts |
| Tokens per decode step | 3.25 | 3.48 | ×1.07 |
| Rubric scores (Scapy /8, kitty /11, maddy /5) | 8, 10, 5 | 8, 11, 5 | unchanged |

Total time and tokens are left out: the agent takes a different path on each run.

## More details

- **Why INT4 KV is slow here:** KV writes always go through Triton, and reads past
  65,536 tokens too. Per step: 53 ms at 4K, 84 ms at 32K, 158 ms at 100K, against
  38 to 39 ms with this branch.
- **FP8 KV gives most of the gain** (about 92 % of the time saved per step), but it
  was not measured alone.
- Tile sizes (Humming, FlashInfer) were chosen on T10 at 110 W. They may not be the
  best choice on 2080 Ti.
- Block verification for DFlash is off in my setup: with it on, rejection sampling
  produced parasite tokens. This matches an open upstream vLLM issue (PR #65176).

## History

| Date | Version | Change |
| --- | --- | --- |
| 2026-12-27 | v0.3.7-post2-lepoulet.1 | First release: the 9 changes above on weicj v0.3.7-post2 |
| 2026-12-27 | v0.3.7-post3-lepoulet.1 | Rebased on weicj v0.3.7-post3, patches unchanged |
