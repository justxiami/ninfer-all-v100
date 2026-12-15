# V100 TP4 measurements / V100 TP4 实测记录

Records collected on the 4 × V100-16GB (SXM2, NVLink) TP4 development host while developing this branch and the engine line it belongs to (November 2026). Every row carries its calibration; the harnesses, nsys traces and model artifacts are not shipped in this repository, so the numbers are an engineering record, not a benchmark suite — re-measure under your own contract before using any of them. Per-change estimates and acceptance notes live in [changelog.md](changelog.md) (31 of the 45 entries carry numbers).

本记录来自 4 × V100-16GB（SXM2、NVLink）TP4 开发机，时间 2026-11 月，对应本分支及其所属引擎线。每行都带口径；测量 harness、nsys trace 与模型工件不在本仓库内，因此这些数字是工程记录而非可复现的 benchmark 套件——采纳前请按自己的方法合同复测。逐改动的预估与验收说明见 [changelog.md](changelog.md)（45 条中 31 条带数字）。

## Setup and protocol / 环境与口径

**EN** — Engine: 4 × Tesla V100-SXM2 16 GB, TP4, CUDA 12.8; Qwen3.8-27B dense NVFP4 artifact (18.42 GiB); int8 KV; `--max-context 262144 --kv-capacity 466944 --max-concurrency 2 --prefill-chunk 8192 --spec mtp --draft-tokens 4`. Decode is reported as end-to-end round time (ms/round) or client tok/s from the request log. Output checks are greedy `top_k=1` text hashes (e.g. `9720e945b811a6bc`) or response sha16; arithmetic-neutral changes are required to stay byte-identical before adoption. End-to-end A/B arms either flip one env knob on the same binary or boot fresh per arm, interleaved; op-level numbers are nsys/ncu per-kernel medians or isolated kernel benchmarks and do not by themselves imply an end-to-end gain.

**中文** — 引擎：4 × Tesla V100-SXM2 16 GB、TP4、CUDA 12.8；Qwen3.8-27B dense NVFP4 工件（18.42 GiB）；int8 KV；`--max-context 262144 --kv-capacity 466944 --max-concurrency 2 --prefill-chunk 8192 --spec mtp --draft-tokens 4`。decode 报端到端轮时间（ms/轮）或请求日志里的客户端 tok/s。输出校验用贪心 `top_k=1` 文本哈希（如 `9720e945b811a6bc`）或响应 sha16；算术中性的改动必须保持逐字节一致才允许采纳。端到端 A/B 要么同一二进制只翻一个 env 旋钮、要么每臂 fresh 重启并交错进行；算子级数字是 nsys/ncu per-kernel 中位或隔离 kernel bench，本身不蕴含端到端收益。

## Headline records / 主要记录

| Date | Record | Result | Calibration |
|---|---|---|---|
| 2026-11-18 | QPN decode-lane launch/precast wins defaulted (`NINFER_QPN_PAIR_GROUPED`, `NINFER_Q8_PREPACK=mtp`, `NINFER_QPN_GROUPED_PRECAST`, `NINFER_Q8_GROUPED`) | 20.03 → 18.47 ms/round combined; per knob −0.25 / −0.24 + −0.31 / −0.29 / −0.63 ms/round | each A/B'd in its own window, `verify_numerics` byte-identical |
| 2026-11-18 | `NINFER_QPN_GROUPED`: one launch for a layer's q/k/v/z shards | 104.4 → 122.8 tok/s wall best (+17.6%); k=1536 eight-warp schedule +1.2% alone | 4 runs per arm, outputs byte-identical (3 prompts × 160 greedy tokens, full message JSON) |
| 2026-11-21 | MTP exact-q + verify split floor 160 | essay 2048 en/zh/mixed: 137.5/139.8/143.7 → 162.2/161.1/171.3 tok/s (+15–19%); 64k 134.8 → 154.7 (+15%); 120k 112.8 → 131.9 (+17%) | greedy probe + 12-question 128k soak; MTP exact-q acceptance 27% → 37–45%, tok/round 2.03–2.17 → 2.46–2.68, round time +3.5%; split floor 160: long-window round −7% (64k −1.32 ms, 120k −1.36 ms). Caveat: the essay probe reads ~17 pp more pessimistic than real traffic |
| 2026-11-24 | `gather_ranges` flat kernel (TP exchange), deployed | peer 95.5 → 163.8 GB/s (1.72×); 130k cold prefill 52.265/52.577 → 51.135/51.414 s (−1.1 s, −2.2%) | same binary A/B; `top_k=1` text_sha identical; 4/4 gates; 12/12 128k soak; positive control hits |
| 2026-11-26 | Arm-W: wide decode projections (o_proj 5120×1536, down 5120×4352) read a single half activation image, deployed | e2e −2.48% (−0.361 ms/round) | interleaved A/B; response sha16 byte-identical; post-swap rechecks: 4/4 gates, 12/12 soak, 130k cold prefill 51.226 s vs 51.27 s reference median (no regression) |
| 2026-11-26 | Decode round breakdown (deployed build, 18.7 ms/round) | GEMM 9.0 + verify 3.1 + draft/GDN/norm 5.9 + four-card idle 1.2 ms | trace attribution; per-class re-account (r3): production gate_up median 34.91 µs = 717 GB/s (at the read ceiling); remaining margin o_proj+down 1.29 ms (78%) + qkv 0.28 + gate_up 0.09 ≈ 1.66 ms/round |
| 2026-11-24 | 130k prefill breakdown (52.3 s) | attention 16.2 + cuBLAS GEMM 17.8 (77% peak) + GDN 5.8 + exchange 5.1 + other 4.3 s | trace attribution; attention 624 GB/s, R-shape already optimal |

## Negative and corrected results / 负结果与更正

| Object | Outcome | Calibration |
|---|---|---|
| `NINFER_TP_NCCL` (NCCL branch of the TP reduce) | measured −10%, kept disabled | early-port measurement recorded in the first commit |
| `NINFER_TP4_QPN_STREAM=0` | isolated o_proj −17.5% / down −8.1% (−0.289 ms/round) but e2e **+6.95% slower**; not adopted | interleaved e2e A/B; the isolated arm misses L2 protection `__ldcs` gives real rounds |
| `NINFER_QPN_DOWN_UNROLL2=1` | isolated down −6.6% but e2e **+0.28% slower**; not adopted | same |
| `NINFER_QPN_GATEUP_PAIRED=1` | decode no-op: 0 fused launches (the wrapper only enters in prefill) | same |
| "gate_up has 1.28 ms/round non-memory cost" | **disproved** as a dtype artifact: production gate_up is `__half`, median 34.91 µs = 717 GB/s; the bench-plan arm ran `__nv_bfloat16` (1.54×) | ncu/trace per-kernel attribution |
| GDN `kDvPerWarp` 4→2 | +0.09% (within noise) and changes the arithmetic (both responses differ); not adopted | interleaved e2e A/B |
| CUDA graph / `<20 µs` kernel gaps | graph measured slower; 1.26 ms/card of <20 µs gaps is essentially unrecoverable; dev1–3's 1.8 ms waiting on rank0 does not reduce wall clock | trace |
| Verify split-floor sweep | 85/128/160/192/256 → 216/298/345/225/274 GB/s; 160 is the U-shaped optimum | isolated benchmark |
| Prefill chunk | 4096 → 62.77 s / 8192 → 52.51 s / 16384 → 52.54 s; 8192 already optimal | e2e |
| R=128 attention | 130k prefill 406.44 s vs 52.37 s (7.8× slower) | e2e |
| Fusing the AR into the downstream kernel | 48 µs slower than split | trace |

## Reproducibility / 可复现性

**EN** — Builds: see the [README](../../README.md) Build section and [docs/build-linux.md](../build-linux.md). The measurement harnesses, kernels benchmarks (`ninfer-qpn-kernel-bench`), nsys traces and the model artifact are not part of this repository; the table above is the record of the numbers themselves.

**中文** — 构建见 [README](../../README.md) 的 Build 节与 [docs/build-linux.md](../build-linux.md)。测量 harness、kernel 标尺（`ninfer-qpn-kernel-bench`）、nsys trace 与模型工件不在本仓库内；上表就是这些数字本身的记录。
