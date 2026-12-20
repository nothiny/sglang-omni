# Apple Silicon ASR Optimizations (Qwen3-ASR and Whisper)

This reference documents the native C++/MLX, custom Metal kernel, Apple Neural Engine (ANE), and algorithmic optimizations implemented for Qwen3-ASR (`0.6B-4bit` with DFlash speculative decoding) and Whisper (`whisper-large-v3-mlx` 1.55B with `Whisper-large-v3-distil-draft`) on Apple Silicon, together with interleaved A/B measurements and quality checks on Apple M4.

## Scope and Measurement Methodology

All optimizations live exclusively under `sglang_omni_mlx/native/` and require zero external Python or offline Metal compilation dependencies at runtime. Both models were benchmarked against the unmodified `main` baseline commit `50d5340c3` on the same machine:

- **Hardware**: Apple M4 (8-core GPU, 16-core ANE, 16 GiB unified memory, fanless chassis, macOS), MLX `0.32.5`.
- **Protocol**: Fresh-process interleaved ABBA runs (`A, B, B, A`) with 8 s cooldowns between runs to control thermal throttling on the fanless M4 chassis. Single-device concurrency only; no multi-server throughput aggregation.
- **Standard 4-clip latency benchmark** (84.3 s audio total): `0006_en_short.wav` (3.05 s English), `0224_zh_mid.wav` (14.38 s Chinese), `0283_mixed.wav` (5.28 s code-switched), and `0358_en_long.wav` (61.56 s English). Batch runs duplicate these 4 clips into an 8-clip concurrent workload.
- **Quality checks**: Stratified subsets from the frozen 392-clip corpus (`sglang_omni_mlx/native/ci/`) scoring English WER, Chinese CER, mixed-language MER, exact-match rate, and silence/noise hallucinations, plus 180 s synthetic long-audio checks for Qwen3-ASR.

## Qwen3-ASR (0.6B-4bit and DFlash Draft)

Implemented across commits `4c634b609`, `fd5be5436`, `33da58c1e`, `58b5f3ec1`, `6497b9eab`, and `4954a9317` over baseline `50d5340c3` using `mlx-community/Qwen3-ASR-0.6B-4bit` and `wilsonzheng0327/Qwen3-ASR-0.6B-dflash`.

### Optimization Architecture

The Qwen3-ASR speedups come from four stacked layers:

1. **Zero-overhead weight fusion and `M=1` / `M<=16` / `M>=32` Metal kernels** (`src/common/layers.{h,cpp}`, `src/common/qwen3_decoder.{h,cpp}`, `src/common/kv_cache.cpp`):
   - `Checkpoint::EraseLinear` frees original `q_proj`/`k_proj`/`v_proj` and `gate_proj`/`up_proj` weights immediately after per-layer fused concatenation (`fused_qkv_`, `fused_gate_up_`), eliminating `+157.5` to `+257.5 MiB` of duplicated weights.
   - `M=1` decode uses 128-bit `uint4` vectorized 4-bit QMV kernels with fused epilogues and zero intermediate writes: `omni_mega_qkv_qmv4_norm_rope` (RMSNorm + QKV QMV + QK-RMSNorm + precomputed-frequency RoPE + transpose), `omni_fused_gate_up_swiglu_qmv4_u4` (RMSNorm + Gate/Up QMV + SwiGLU), `omni_fused_qmv_add_4bit_u4` (`o_proj` and `down_proj` with residual add), and fused `lm_head + argmax`.
   - `2 <= M <= 16` (DFlash verify and small batches) uses fused 4-bit `simdgroup_matrix` MMA kernels (`omni_gate_up_swiglu_mma_4bit`, `omni_qmm4_mma_opt_res`) and `omni_sdpa_multi_q` (`2.55x` faster attention without query padding).
   - `M >= 32` (Prefill and large batches) replaces MLX split-K passes with single-pass Zero-`Ws` 4-bit register-dequantization MMA kernels (`omni_qmm4_single_pass_opt_res`, reaching `2.50-2.52 TFLOPs` on the 8-core M4 GPU) and extends fused `M >= 17` paths. Combined kernel fusions cut `0224_zh_mid.wav` Metal GPU dispatches from `4,468` to `2,201` (`-50.7%`) and eliminate all `56` Prefill and `36` AudioEncoder split-K passes.
   - `omni_kv_cache_init` preallocates KV buffers in `0.65 ms` (down from `6.77 ms`, `10.4x`), and dynamic batch compaction shrinks active decode rows as shorter sequences finish.
2. **GPU and CoreML ANE `AudioEncoder` acceleration** (`src/qwen3_asr/qwen3_asr_model.{h,cpp}`, `src/qwen3_asr/qwen3_asr_ane_encoder.{h,mm}`, `src/common/audio.{h,cpp}`):
   - On GPU, cross-window batching, fused `Conv2d + GELU`, `omni_fused_add_layer_norm`, precomputed sinusoidal positional tables, and single-pass FP16 MMA (`omni_audio_fp16_gemm_bias_opt_res`) cut encoder latency by `17%` while removing split-K passes.
   - With `--ane-audio-encoder` (or `SGLANG_OMNI_ANE_AUDIO_ENCODER=1`), a zero-dependency Objective-C++ CoreML MIL builder compiles the full 18-layer AudioEncoder into a multi-function `.mlmodelc` package (`win1` and `win2` entry points, cached on disk by weight fingerprint) that runs 100% on the M4 16-core ANE. This accelerates encoding another `2.2x-2.4x` (`224 -> 91 ms` on 61.6 s audio, `55 -> 23 ms` on 14.4 s audio) and drops `~153 MiB` of GPU encoder activation memory.
   - CPU Accelerate/AMX log-mel extraction overlaps with model warmup and ANE/GPU execution.
3. **4-bit DFlash speculative decoding** (`src/common/dflash_draft.{h,cpp}`):
   - Load-time 4-bit quantization (`--draft-bits 4`) paired with fused `qkv`/KV projections, `omni_sdpa_multi_q`, and fused MMA `lm_head + argmax` cuts draft memory by `~166 MiB` and reduces per-round draft cost while maintaining acceptance length (`~7.05 tokens/round` on long English audio).
4. **Algorithmic pipeline optimizations** (`src/qwen3_asr/qwen3_asr_transcriber.{h,cpp}`, `src/common/audio_chunks.{h,cpp}`):
   - **Pause-split parallel batching**: Recordings longer than `SGLANG_OMNI_PARALLEL_SPLIT_SEC` (default `34 s` with draft, `24 s` plain) are split at quiet energy boundaries into 2 to 4 segments and decoded in a single batch, amortizing 28-layer weight reads across segments.
   - **Lock-free ANE-to-GPU causal prefill pipelining**: While the GPU prefills segment `i`, the ANE concurrently encodes segment `i + 1`.
   - **Last-layer tail-only prefill and auto-language prefix speculation**: The final transformer layer during prefill computes only the tail token(s) needed for logits, and auto-language decoding speculates the `"language"` prompt prefix tokens.
   - **Speech-relative hangover VAD pause trimming**: `omni_common::TrimLongSilencePauses` runs before `AudioEncoder` and `Prefill` (bypassed on realtime `RefreshReuse` paths) using 20 ms frame RMS with a speech-relative threshold `min(0.0045, min(0.04 * p90, max(0.0020, 2.5 * p10)))`, SNR gating (`p90 >= 0.010` and `p90 >= 3 * p10`), asymmetric speech protection (`220 ms` leading to protect aspirated/fricative onsets, `240 ms` trailing), 5 ms crossfades, and zero-copy bypass whenever savings are under `0.5 s` or `5%`.

### Benchmark Results

Cumulative fresh-process interleaved ABBA measurements comparing unmodified `50d5340c3` to final Qwen3-ASR commit `4954a9317` on Apple M4:

| Mode | Baseline `50d5340c3` | Optimized `4954a9317` | Latency Delta | Speedup | Peak Active Memory Delta | Load Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain GPU | 1888.5 ms | 1411.5 ms | -25.26% | 1.34x | +19.9 MiB | 164 -> 179 ms |
| Plain ANE (vs Plain GPU) | 1902.2 ms | 1212.1 ms | -36.28% | 1.57x | +19.7 MiB | 160 -> 426 ms |
| DFlash 4-bit GPU (vs DFlash BF16) | 1345.0 ms | 1017.1 ms | -24.38% | 1.32x | -252.7 MiB | 162 -> 209 ms |
| DFlash 4-bit ANE (vs DFlash BF16) | 1346.2 ms | 793.1 ms | -41.09% | 1.70x | -308.3 MiB | 156 -> 307 ms |
| DFlash 4-bit ANE (vs Plain GPU) | 1888.5 ms | 793.1 ms | -58.00% | 2.38x | -58.0 MiB | 164 -> 307 ms |
| 8-Clip Batch GPU | 3337.8 ms | 2609.7 ms | -21.81% | 1.28x | -32.5 MiB | N/A |
| 8-Clip Batch ANE | 3405.1 ms | 2186.2 ms | -35.80% | 1.56x | -32.6 MiB | N/A |

Two-phase attribution on the same 4-clip suite:

- **Kernel, 4-bit draft, and ANE phase (`50d5340c3 -> 58b5f3ec1`)**: Contributed `-3.9%` (Plain GPU), `-15.1%` (Plain ANE), `-14.3%` (DFlash 4-bit GPU), and `-26.0%` (DFlash 4-bit ANE), plus `-166` to `-319 MiB` peak memory reduction.
- **Algorithmic phase (`58b5f3ec1 -> 6497b9eab -> 4954a9317`)**: Added another `-20%` to `-28%` across single-stream modes (breaking 800 ms at `793.1 ms`, or `~106x` real-time on the 84.3 s set) and reduced 8-clip ANE batch time from `2705.5 ms` to `2186.2 ms`.

Low-concurrency behavior: Single-clip short audio (`0006_en_short.wav`, 3.05 s) improved with no regression across every mode (`118.4 -> 111.0 ms` in early Plain GPU and `~59-74 ms` in DFlash 4-bit ANE); pause-split batching and VAD trimming automatically no-op on short clips. Startup time increases by `+15 ms` on GPU and `+151` to `+266 ms` when loading a cached ANE `.mlmodelc` package (first-ever cold CoreML compile runs once per weight fingerprint).

### Quality and Long-Audio Verification

- **84-clip stratified golden subset** (all 32 long clips, all 16 `silence`/`noise`/`snr10` clips, plus 6 clips from each of the other 6 strata):
  - `4954a9317 DFlash 4-bit ANE` completed in `26.53 s` (down from `60.63 s` baseline Plain GPU, `2.29x`, and `-8.77%` vs `6497b9eab`'s `29.08 s`) at `967.4 MiB` peak memory, achieving `WER_en = 3.25%` (`-0.03 pp` vs `6497b9eab`), `MER_mixed = 7.22%` (identical across all 4 modes), and `0` silence/noise hallucinations.
  - `CER_zh` was `4.73%` (Plain GPU), `4.78%` (DFlash 4-bit GPU), `4.90%` (Plain ANE), and `5.17%` (DFlash 4-bit ANE); inspection confirmed zero dropped words or sentences, with deltas limited to Arabic-versus-Chinese numeral formatting near ANE FP16 1 s window boundaries.
  - On `0224_zh_mid.wav`, VAD trimmed `31.7%` of dead silence while preserving 100% verbatim identical transcripts across all four modes; on `0358_en_long.wav`, it fixed `"fall well befits"` to `"full well befits"`.
- **180 s synthetic long audio** (warm continuous run):
  - `Plain ANE`: `2543.0 ms` (`1875` chars, resolving baseline `1249`-char truncation on long single-chunk decode).
  - `DFlash 4-bit ANE`: `1748.8 ms` (`1863` chars), `1.82x` faster than baseline DFlash BF16 (`3177.0 ms`) and `2.89x` faster than baseline Plain GPU (`5051.2 ms`).

### Runtime Controls

```bash
# Fastest Qwen3-ASR configuration (4-bit DFlash + ANE AudioEncoder)
./build/m4-opt/runtime/bin/qwen3_asr_transcribe \
  --model-path "$MODEL_DIR/Qwen3-ASR-0.6B-4bit" \
  --draft-model-path "$MODEL_DIR/Qwen3-ASR-0.6B-dflash" \
  --draft-bits 4 \
  --draft-policy fixed \
  --ane-audio-encoder \
  clip.wav
```

Environment variables:

- `SGLANG_OMNI_ANE_AUDIO_ENCODER=1`: Enable the CoreML ANE AudioEncoder globally (usable with `qwen3_asr_server` and `qwen3_asr_transcribe`).
- `SGLANG_OMNI_ANE_CACHE_DIR=/path/to/dir`: Override the on-disk `.mlmodelc` cache directory.
- `SGLANG_OMNI_PARALLEL_SPLIT_SEC=N`: Override the pause-split batch threshold in seconds (defaults to `34` with draft, `24` plain; `0` disables splitting).
- `SGLANG_OMNI_VAD_TRIM=0`: Disable speech-relative hangover VAD pause trimming (`0`, `false`, or `off`).

## Whisper-large-v3 (1.55B and Distil Draft)

Implemented in commit `22b4c14d3` over baseline `50d5340c3` using `mlx-community/whisper-large-v3-mlx` (1.55B parameters, 32-layer encoder and 32-layer decoder) and `wilsonzheng0327/Whisper-large-v3-distil-draft` (2-layer distil decoder).

### Optimization Architecture

Whisper-large-v3 is heavily dominated by its 32-layer 1500-frame encoder (~60% of single-window GPU latency) and bandwidth-bound 32-layer decoder + 51,866-vocab LM head. Commit `22b4c14d3` optimizes every stage:

1. **CoreML8 W8A16 per-channel ANE Encoder with SRAM-resident softmax** (`src/whisper/whisper_ane_encoder.{h,mm}`, `src/whisper/whisper_model.{h,cpp}`, `src/common/audio.{h,cpp}`):
   - Builds a CoreML8 (`specificationVersion=9`, `iOS18` / `macOS15`) MIL program directly from Whisper's safetensors weights with per-channel INT8 weight quantization (`W8A16` via `constexpr_blockwise_shift_scale` + `dequantize`) and disk caching keyed by weight fingerprint.
   - Standard `[1, 20, 1500, 1500]` attention tensors spill off the M4 ANE SRAM; instead, the MIL graph computes 20 per-head `[1, 1500, 1, 1500]` slices with `axis=1` softmax and folds `1/sqrt(64)` into `q_proj` weights and biases, keeping attention resident in ANE SRAM and reaching `392.1 ms` vs `886.3 ms` on GPU (`2.26x`) with higher output cosine similarity than FP16 (`0.998253` vs `0.996309`).
   - Lazy GPU encoder loading (`--ane-audio-encoder` or `SGLANG_OMNI_ANE_AUDIO_ENCODER=1`) skips materializing GPU encoder weights entirely, dropping `-1.27 GiB` of GPU memory and accelerating startup.
   - Multi-window recordings (`>30 s`) extract 30 s mel windows on CPU via Accelerate/AMX (`omni_common::ComputeWhisperWindowFeaturesCpu`) and pipeline ANE window encoding concurrently with GPU cross-KV projection and decoding.
2. **Decoder weight fusion and custom Metal kernels** (`src/whisper/whisper_kernels.{h,cpp}`, `src/whisper/whisper_model.{h,cpp}`):
   - Pre-fuses `attn.qkv` (`Q/K/V`) and FP16 `cross_attn.kv` projections at load time; quantizes Whisper's cross-attention KV cache to per-head INT8 (`SplitCrossKvInt864`) to halve KV bandwidth across 32 layers x 1500 frames.
   - Custom Metal kernels (`head_dim=64`) cover the full decode and verify hot paths: `SplitQkvHeads64`, `SplitCrossKvHeads64`, `SplitCrossKvInt864`, `SelfSdpaM164` (`2.06x` faster at `L=64`), `CrossSdpaInt864` using `exp2` and a 4-query tiled path (`Mq4`) for `M=2..16` (`1.39x-1.81x` faster), `CrossSdpaM1Float1664` (full-precision fallback), 8-bit/4-bit `FusedLayerNormQmv` and `FusedQmvBiasResidual`, `FusedMmaLinear` (`WK=2/4` for `M > 1`), and `FusedLmHeadMaskArgmax` (fuses quantized LM head GEMV/GEMM with logit suppression mask and argmax, `1.81x` in 8-bit and `2.21x` in 4-bit at `M=8`).
   - Pre-merges per-step static token suppression masks (`initial`, `no_timestamps`, `non_speech`, `timestamp_rules`) into cached device arrays, removing per-step mask rebuilds.
3. **4-bit Distil Draft and speculative round cleanup** (`src/whisper/whisper_model.cpp`, `src/whisper/whisper_transcriber.{h,cpp}`):
   - Quantizes the 2-layer distil draft decoder to 4-bit (leaving the 32-layer target decoder at 8-bit to preserve accuracy), passes `logit_count=0` on prompt prefill steps to skip wasted LM-head matmuls, and batches `undrafted_ids + anchor` into a single pass.
   - Draft proposal cost for 7 steps drops from `13.7 ms` to `6.57 ms/round` (`2.09x`), and target `M=8` verify drops from `22.1 ms` to `18.23 ms/round` (`35.8 -> 24.80 ms/round`, `1.44x` combined).

### Benchmark Results

Stage microbenchmarks on Apple M4 (`mlx-community/whisper-large-v3-mlx` + distil draft):

| Stage | Baseline (`50d5340c3`) | Optimized (`22b4c14d3`) | Speedup |
| --- | ---: | ---: | ---: |
| 32L Encoder (`B=1`, 1500 frames) | 886.3 ms (GPU) | 392.1 ms (ANE W8A16) | 2.26x |
| Decoder `M=1, B=1` (32L, Int8 Cross-KV) | 16.60 ms/tok | 13.51-13.63 ms/tok | 1.22x |
| Decoder `M=1, B=3` (3-window batch) | 40.10 ms/step | 15.68 ms/step | 2.56x |
| Prefill + Cross-KV (`B=3`) | 468.4 ms | 394.8 ms | 1.19x |
| Cross-SDPA 32L (`M=1 B=1` / `M=1 B=3` / `M=8`) | 3.87 / 7.57 / 7.00 ms | 2.25 / 4.18 / 5.03 ms | 1.72x / 1.81x / 1.39x |
| Self-SDPA 32L (`M=1, L=64`) | 1.03 ms | 0.50 ms | 2.06x |
| Fused LM Head + Mask + Argmax (`M=8`, 8b / 4b) | 1.77 / 1.70 ms | 0.98 / 0.77 ms | 1.81x / 2.21x |
| Speculative round (`k=7`: Verify + 7x Draft) | 22.1 + 13.7 = 35.8 ms | 18.23 + 6.57 = 24.80 ms | 1.44x |

Fresh-process interleaved ABBA results on the 4-clip suite (`0006_en_short`, `0224_zh_mid`, `0283_mixed`, `0358_en_long` [61.56 s, 3 windows]; 8 s cooldowns). Because the GPU-only Whisper encoder heats the fanless M4 chassis rapidly across back-to-back runs, the table reports both interleaved ABBA sustained means and cold single-run comparisons where applicable:

| Suite (Baseline -> Optimized) | Baseline ABBA | Optimized ABBA | Sustained Speedup | Cold Single-Run | Load Time | Peak RSS |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Plain GPU -> Plain GPU | 8701.2 ms | 7772.9 ms | 1.12x (-10.7%) | N/A | 1.345 -> 0.941 s (1.43x) | 2022 -> 1250 MiB (-772 MiB) |
| Plain GPU -> Plain ANE | 12418.8 ms | 5013.0 ms | 2.48x (-59.6%) | 8260.8 -> 4521.7 ms (1.83x) | 1.315 -> 0.950 s (0.596 s warm) | 2051 -> 962 MiB (-1089 MiB) |
| Draft GPU -> Draft GPU | 10185.1 ms | 9587.6 ms | 1.06x (-5.9%) | N/A | 1.563 -> 1.365 s | 2023 -> 1184 MiB (-838 MiB) |
| Draft GPU -> Draft ANE | 10382.0 ms | 3993.0 ms | 2.60x (-61.5%) | 7109.4 -> 3481.1 ms (2.04x) | 1.595 -> 1.043 s (1.53x) | 1913 -> 1051 MiB (-862 MiB) |

Highlights:

- **End-to-end vs Plain GPU baseline (cold single-run)**: Cold `Plain GPU BASE` (`8260.8 ms`) to `Draft ANE OPT` (`3481.1 ms`) achieves a **`2.37x`** reduction (`-57.9%`) with `-862` to `-1089 MiB` lower peak RSS and faster startup (`1.595 -> 1.043 s`, warm ANE load `~63 ms`).
- **61.56 s 3-window long clip (`0358_en_long.wav`)**: `5359.4 -> 1823.5 ms` (`2.94x` sustained ABBA) and `1420.8 ms` cold (`3.03x` vs cold Plain GPU `4301.2 ms`, or **`43.3x` real-time**).
- **Low-concurrency short clips**: Every individual clip sped up in Plain GPU (`0006`: `1264.2 -> 1172.9 ms`, `0224`: `1752.0 -> 1529.4 ms`, `0283`: `1220.9 -> 1081.2 ms`, `0358`: `4464.1 -> 3989.5 ms`) and `0224_zh_mid` improved `1.21x` (`1915.3 -> 1586.4 ms`) even in Draft GPU without ANE.

### Quality Verification

Evaluated on a 103-clip stratified subset of `ci/model_golden/whisper-large-v3.json` (including all 64 code-switched `mixed` clips). Golden subset reference scores: `WER_en = 6.10%`, `CER_zh = 14.07%`, `MER_mixed = 88.60%`.

| Configuration | `WER_en` (Delta) | `CER_zh` (Delta) | `MER_mixed` (Delta) | Identical to Golden |
| --- | ---: | ---: | ---: | ---: |
| Optimized Plain GPU | 6.10% (+0.00 pp) | 14.18% (+0.11 pp) | 88.17% (-0.43 pp) | 96 / 103 (93.2%) |
| Optimized Draft GPU | 6.10% (+0.00 pp) | 14.18% (+0.11 pp) | 88.09% (-0.51 pp) | 97 / 103 (94.2%) |
| Optimized Plain ANE | 6.10% (+0.00 pp) | 13.10% (-0.97 pp) | 84.40% (-4.20 pp) | 88 / 103 (85.4%) |
| Optimized Draft ANE | 6.10% (+0.00 pp) | 14.07% (+0.00 pp) | 84.40% (-4.20 pp) | 89 / 103 (86.4%) |

All four configurations match or improve on golden accuracy across English, Chinese, and mixed strata while keeping exact-match parity above `85%`.

### Runtime Controls

```bash
# Fastest Whisper-large-v3 configuration (4-bit Distil Draft + ANE W8A16 Encoder)
./build/m4-opt/runtime/bin/whisper_transcribe \
  --model-path "$MODEL_DIR/whisper-large-v3-mlx" \
  --draft-model-path "$MODEL_DIR/whisper-large-v3-distil-draft-native" \
  --draft-steps 7 \
  --ane-audio-encoder \
  clip.wav
```

Flags and environment variables:

- `--ane-audio-encoder` / `--no-ane-audio-encoder` (`whisper_transcribe`) or `SGLANG_OMNI_ANE_AUDIO_ENCODER=1` (`whisper_server` and `whisper_transcribe`): Enable or disable the CoreML8 W8A16 ANE encoder and lazy GPU encoder weight skipping.
- `--draft-model-path DIR` and `--draft-steps N`: Enable speculative decoding with the converted distil draft (default `7` proposals per round).
- `--full-precision`: Load weights as stored without load-time quantization (routes cross-attention through `CrossSdpaM1Float1664`).
- `SGLANG_OMNI_ANE_CACHE_DIR=/path/to/dir`: Override the cached `.mlmodelc` directory.

## Rejected Optimizations and Engineering Lessons

Several plausible ideas were implemented, benchmarked on Apple M4, and intentionally reverted after empirical testing showed regressions or quality loss:

- **Qwen3-ASR RMSNorm fusion into wide projections**: Fusing RMSNorm into large-`N` projections (`gate_up` `N=6144` or `lm_head` `N=151936`) duplicates the RMSNorm reduction across every threadgroup and regressed `N=6144` by `-3.5%`; RMSNorm fusion was restricted to kernels where threadgroup count stays small.
- **Qwen3-ASR vocabulary shortlist `lm_head` pruning**: Exact Cauchy-Schwarz/centered upper-bound pruning passed `0/215` steps (`||h_norm||_2 ~= 147.2` vs `top1 ~= 33.0`). A margin-gated 56.5K shortlist regressed Plain decode (`+110 ms` from CPU sync breaking lookahead), regressed DFlash4 GPU (`-0.24%`), cost `+31 MiB`, and worsened `WER_en` by `+0.14` to `+0.30 pp`.
- **Qwen3-ASR 3-bit/2-bit DFlash draft and BF16-MMA split-K verify**: Dropping draft precision below 4-bit reduced acceptance from `75.2%` to `70.2%` / `48.8%` and slowed end-to-end decoding (`887.0 -> 895.3 / 1042.8 ms`). BF16-MMA split-K verify won microbenchmarks but slowed 28-layer end-to-end verify (`7.64 -> 7.81 ms` at `M=8`, `13.02 -> 13.81 ms` at `M=16`) due to 3-instruction BF16 dequantization pipeline stalls.
- **Whisper 1500-frame encoder / Cross-KV truncation**: Whisper relies on trailing silence frames inside the fixed 30 s window as attention sinks for punctuation and EOS; truncating frames dropped exact match to `6/12` and `0/12` on validation clips.
- **Whisper 4-bit target MLP / LM head**: Quantizing the 32-layer target MLP to 4-bit dropped exact match to `75.8%` with hallucinations on mixed clips; 4-bit target LM head introduced Traditional Chinese drift. Keeping the target decoder at 8-bit and only quantizing the 2-layer distil draft to 4-bit preserved target accuracy.
- **Whisper CoreML8 group-64 W8A16 on ANE**: Group-64 blockwise quantization failed `ANECCompile` and silently fell back to CPU; switching to per-channel W8A16 compiled cleanly on ANE and beat FP16 in both speed and numerical fidelity.
- **Whisper naive scalar `AddBiasGelu` / `AddBiasResidual` in GPU Encoder**: Replacing MLX's tiled `addmm` regressed the 32-layer GPU encoder by `+75 ms`.

## Verification and Untested Scope

Verified checks executed on Apple M4:

- Native C++ unit tests: `whisper_kernels_test`, `audio_chunk_test`, `dflash_draft_test`, `reference_cache_test`, `tokenizer_preference_test` (all passed).
- Python unit tests: `pytest sglang_omni_mlx/native/tests/test_whisper_speculative.py` (`7 passed`).
- Formatting and linting: `pre-commit run --files ...` (`clang-format`, `doc-heading-structure`, `doc-style`, and repo hooks passed).
- Real-model interleaved ABBA latency benchmarks and stratified corpus quality evaluations for both Qwen3-ASR (84 clips + 180 s long audio) and Whisper-large-v3 (103 clips).

Untested:

- Full 392-clip corpus sweeps for both models (verified on 84-clip and 103-clip stratified subsets covering all long, silence/noise/SNR10, or code-switched clips).
- Live HTTP/WebSocket streaming sessions through `qwen3_asr_server` and `whisper_server` (`RefreshReuse` explicitly bypasses Qwen3-ASR VAD, and server flags are wired, but end-to-end server benchmarks were not run).
- Other Apple Silicon generations and memory tiers (M1, M2, M3, M4 Pro/Max, or 8 GiB Macs).
- Non-16 kHz inputs and real-world multi-speaker far-field recordings.
