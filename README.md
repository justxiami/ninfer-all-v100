# NInfer-all V100 TP4 — the 4 × V100 (SM70) optimization line on ninfer-all · ninfer-all 之上的 4 × V100（SM70）优化线

[Change history (45 entries, verbatim)](docs/v100-tp4/changelog.md) · 各节中英双语并列；本文不含部署机私有路径。

> Fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0) at baseline commit `40d913db2` (merge of upstream PR #355, 2026-11-13). Branch `v100-tp4` carries **45 engine changes** (author dates 2026-11-17/18) — the V100 tensor-parallel optimization line of a production-class serving engine running Qwen3.8-27B (dense, NVFP4) on 4 × V100-16GB (SXM2, NVLink, CUDA 12.8).
>
> 本仓库是 [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)（Apache-2.0）在基线提交 `40d913db2`（上游 PR #355 合并，2026-11-13）上的 fork。`v100-tp4` 分支携带 **45 个引擎改动**（作者日期 2026-11-17/18），即一台 4 × V100-16GB（SXM2、NVLink，CUDA 12.8）上跑 Qwen3.8-27B（dense、NVFP4）的生产级服务引擎的 V100 张量并行优化线。

## TL;DR / 一句话简介

**EN** — Forty-five env-gated changes in four areas, each individually rollbackable: **(1) QPN decode lane** — gate/up fused into one paired launch (`NINFER_QPN_GATEUP_PAIRED`), one FP16 activation image for the wide decode projections (`NINFER_QPN_WIDE_PRECAST`), and the four measured launch/precast wins promoted to the default path; **(2) MTP stem & draft** — the stem's two adjacent norms in one launch (`NINFER_MTP_RMSNORM_PAIR`), draft-step graph replay with this round's window patched in (`NINFER_MTP_DRAFT_GRAPH`), the fc contracted by k-shard per rank (`NINFER_MTP_FC_KSHARD`) plus a replicated prepacked fc (`NINFER_MTP_FC_PARALLEL`), stem broadcast fanned out on one side stream per peer (`NINFER_MTP_STEM_STREAMS`); **(3) TP communication** — a divided head gathered/moved with the push exchange's own stores and with the NCCL group (`NINFER_TP_PEER_HEAD`, `NINFER_TP_NCCL_HEAD`), every head shape warmed eagerly before the first CUDA-graph capture; **(4) Q4 draft head** — load-time prepack into the QPN decode-lane order made the default path (`NINFER_Q4_PREPACK`), with a tile-scale stride fix and paired-arm diagnostics. Where a knob's arithmetic is neutral, the greedy output contract stays byte-identical (sha-verified A/B).

**中文** — 45 个 env 开关门控的改动，分四块，每项可单独回滚：**(1) QPN decode 通道**——gate/up 合成一次成对发射（`NINFER_QPN_GATEUP_PAIRED`）、宽投影共用一张 FP16 激活图（`NINFER_QPN_WIDE_PRECAST`）、四项实测 launch/precast 收益转为默认路径；**(2) MTP stem 与草稿**——stem 相邻两个 norm 合并发射（`NINFER_MTP_RMSNORM_PAIR`）、草稿步从图重放并补丁当轮窗口（`NINFER_MTP_DRAFT_GRAPH`）、fc 按 rank 做 k-分片收缩（`NINFER_MTP_FC_KSHARD`）并复制预打包 fc（`NINFER_MTP_FC_PARALLEL`）、stem 广播每 peer 一条 side stream 展开（`NINFER_MTP_STEM_STREAMS`）；**(3) TP 通信**——切分头用 push exchange 自身的 store 搬运、用 NCCL group 收集（`NINFER_TP_PEER_HEAD`、`NINFER_TP_NCCL_HEAD`），首次 CUDA graph 捕获前把全部头形 eager 预热；**(4) Q4 草稿头**——加载期预打包进 QPN decode 通道序并转为默认路径（`NINFER_Q4_PREPACK`），含 tile scale stride 修复与成对臂诊断。算术中性处贪心输出保持逐字节一致（sha 验证 A/B）。

## Why this fork / 为什么有这个分支

**EN** — Upstream `iamwavecut/ninfer-all` is a cross-generation consolidation line (Pascal → Blackwell); its active development is driven by newer cards (device profiles, routes, new-model bring-up), and the Volta tier is carried for compatibility. The work recorded here was built and measured on 4 × V100-16GB (SXM2, NVLink, CUDA 12.8) against Qwen3.8-27B (dense, NVFP4) and was never upstreamed: this fork exists to publish that V100 TP4 line in reproducible form. Three design choices follow from that purpose. Every change is env-gated so it can be A/B'd and rolled back on its own; where a knob's arithmetic is neutral, the greedy-output contract stays byte-identical (sha-verified). The baseline is pinned (`40d913db2`) and upstream is not tracked automatically — rebasing onto a newer upstream is a separate decision that needs its own paired measurements. And the repository is a source record only: no binaries, no deployment scripts, no host configs. Each changelog entry carries its own rationale: the problem it solves, the measured effect, the env knob, and the rollback.

**中文** — 上游 `iamwavecut/ninfer-all` 是覆盖 Pascal → Blackwell 的跨代整合线，近期开发集中在新卡（设备 profile、路由、新模型支持），Volta 只按兼容性 tier 维护。本仓库记录的工作是在 4 × V100-16GB（SXM2、NVLink，CUDA 12.8）上针对 Qwen3.8-27B（dense、NVFP4）做出来并实测的，未进上游；这个 fork 的存在就是为了把这条 V100 TP4 线以可复现的形式公开。三个由此而来的设计选择：每个改动都是 env 门控的，可以单独 A/B、单独回滚；算术中性处贪心输出的逐字节一致（sha 验证）不变；基线钉死在 `40d913db2`、不自动跟踪上游——rebase 到更新的上游是另一个决定，需要单独的配对测量；仓库只作源码记录，不带二进制、部署脚本与主机配置。changelog 的每一条都带着自己的原因：解决什么问题、实测效果、对应的 env 开关、怎样回滚。

## Baseline & lineage / 基线与溯源

Base tree: **iamwavecut/ninfer-all @ `40d913db2`** (Apache-2.0; `LICENSE` and `CONTRIBUTORS.md` untouched by this branch). The V100 decode record format interops byte-for-byte with 1Cat-vLLM's SM70 prepack records — kernel bodies are local evolution, not vendored copies; the TP/MTP engineering carries over from the tuxKOH/ninfer-v100xN fork chain. Every `NINFER_*` env knob on this branch is locally authored (verified by a provenance audit on 2026-12-07: 15/15 knobs, zero upstream-master hits). This branch intentionally does **not** track upstream commits after the baseline; rebases are separate, paired-measurement decisions.

基线树：**iamwavecut/ninfer-all @ `40d913db2`**（Apache-2.0；本分支未动 `LICENSE` 与 `CONTRIBUTORS.md`）。V100 decode 记录格式与 1Cat-vLLM 的 SM70 prepack 记录逐字节互通——核体为本地演化而非 vendored 拷贝；TP/MTP 工程承自 tuxKOH/ninfer-v100xN fork 链。本分支所有 `NINFER_*` env 开关均为本机自产（2026-12-07 溯源审计：15/15 个 knob、上游 master 零命中）。本分支**不**跟踪基线之后的上游提交；rebase 是单独的、带配对测量的决定。

## Scope / 分支范围

- **Published here**: the 45-commit line plus this docs commit, on `v100-tp4` (the default branch).
- **Not published**: probe/experiment branches (`attn/*`, `phaseC/*`, `r3/attn` …) remain local; engine binaries, deployment scripts and host configs are not part of this repo.
- Full per-change history: [docs/v100-tp4/changelog.md](docs/v100-tp4/changelog.md) (verbatim subjects + bodies, oldest first).

- **此处发布**：45 提交主线 + 本文档提交，在 `v100-tp4`（默认分支）上。
- **不发布**：探针/实验分支（`attn/*`、`phaseC/*`、`r3/attn` 等）留在本地；引擎二进制、部署脚本与主机配置不属于本仓库。
- 逐改动完整历史见 [docs/v100-tp4/changelog.md](docs/v100-tp4/changelog.md)（提交题目 + 正文逐字，从旧到新）。

## Build / 构建

**EN** — This branch adds source changes only; building follows the baseline tree's guide, [docs/build-linux.md](docs/build-linux.md). A Tesla V100 (`sm_70`) build needs Linux x86-64, CUDA 12.8 or 12.9 (CUDA 13 no longer compiles `sm_70`), GCC 13, `cmake`, `ninja`, `meson`, `pkg-config`, `nasm`, `zlib1g-dev`, `libcurl4-openssl-dev`, and the FFmpeg/dav1d release archives fetched once with `scripts/fetch-media-sources.sh` (SHA-256 pinned). Configure and build:

```bash
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 CUDAHOSTCXX=/usr/bin/g++-13
scripts/fetch-media-sources.sh
cmake -S . -B build-sm70 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DNINFER_BUILD_APPS=ON
cmake --build build-sm70 --parallel
```

Products: `build-sm70/apps/ninfer`, `ninfer-serve`, `ninfer-perplexity`, `ninfer-calibrate`, `ninfer-ngram-profile`. NCCL is optional: if it is not found, the `NINFER_TP_NCCL` reduce reports unavailable. Note: the `.github/workflows/` files are synced from upstream master for branch parity and are not the build path on this branch — build locally as above. Verified from a clean export of `v100-tp4` (12 cores, `--parallel 8`, CUDA 12.8): configure succeeded and all apps linked in ~42 min (`ninfer-serve --version` reports `nvcc 12.8.93, 70`).

**中文** — 本分支只含源码改动，构建走基线树的指南 [docs/build-linux.md](docs/build-linux.md)。Tesla V100（`sm_70`）构建需要 Linux x86-64、CUDA 12.8 或 12.9（CUDA 13 已不能编译 `sm_70`）、GCC 13、`cmake`、`ninja`、`meson`、`pkg-config`、`nasm`、`zlib1g-dev`、`libcurl4-openssl-dev`，以及用 `scripts/fetch-media-sources.sh` 一次性拉取的 FFmpeg/dav1d 发布归档（SHA-256 固定）。配置与构建同上。产物为 `build-sm70/apps/ninfer`、`ninfer-serve`、`ninfer-perplexity`、`ninfer-calibrate`、`ninfer-ngram-profile`。NCCL 可选：找不到时 `NINFER_TP_NCCL` reduce 会报告不可用。注意：`.github/workflows/` 文件为与上游 master 对齐而同步，不是本分支的构建路径——照上面本地构建。已从 `v100-tp4` 的干净导出实测（12 核、`--parallel 8`、CUDA 12.8）：configure 通过，全部 app 约 42 分钟链接完成（`ninfer-serve --version` 报告 `nvcc 12.8.93, 70`）。

## Measured numbers & calibration / 实测数字与口径

Engine-line measurements on the 4×V100 deployment host — these come with their own harnesses (nsys traces, sha-verified byte-identity A/B, fresh-boot pairing) and are **not** per-commit claims nor reproducible from this repository alone:

部署机（4×V100）上的引擎线实测——各有自己的 harness（nsys trace、sha 逐字节一致 A/B、fresh-boot 配对），**不是**逐提交声明，也不能仅凭本仓库复现：

| Measurement | Result | Calibration |
|---|---|---|
| exact-q top-k (candidate merge) | 0.444 → 0.283 ms/round | nsys, three consistent runs; grid 4096-thread → 256/split=80 + block-wide argmax k-way merge, registers 51 → 32 |
| TP gather (peer path) | 95.5 → 163.8 GB/s | flat kernel swap; sha byte-identical outputs, 12-question soak, 130k cold prefill −1.1 s (52.27 → 51.13/51.41) |
| Wide-decode combined build (deployed) | e2e −2.48% | byte-identical output; Arm-W + cache-observation schema 30, 2026-11-26 |
| Arithmetic-neutral knobs (measured, pending/promoted per arm) | `NINFER_QPN_DOWN_UNROLL2=1`: down −6.6%; `NINFER_TP4_QPN_STREAM=0`: o_proj −17.5% / down −8.1% | per-op trace attribution; the "gate_up gap" was disproved as a dtype artifact (`__half` 717 GB/s at the read ceiling vs a `__nv_bfloat16` bench arm) |

Re-measure under your own contract before adopting any number here. 采纳本表任何数字前，先按你自己的方法合同复测。

Full records, platform breakdown and the negative/corrected results: [docs/v100-tp4/measurements.md](docs/v100-tp4/measurements.md). 完整记录、平台分解与负结果/更正见 [docs/v100-tp4/measurements.md](docs/v100-tp4/measurements.md)。

## License / 许可

Apache-2.0, same as upstream; `LICENSE` and `CONTRIBUTORS.md` are unchanged from the baseline tree. Contributions on this branch are made under the same license.

Apache-2.0，与上游一致；`LICENSE` 与 `CONTRIBUTORS.md` 相对基线树未改动。本分支上的贡献以同一许可作出。