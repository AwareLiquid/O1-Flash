# O1-Flash — 端侧 System One 决策模型

**Typed decisions, not text.** O1-Flash is the O-series (attention-free ARR)
line of AwareLiquid, re-cast as a System One model in the spirit of
TypeSafe's Jev (Sept 2026): state in, calibrated parallel probabilities out.
No text generation exists anywhere in the output path.

```
state text/JSON ──> liquid recurrent core (O(1) carried state)
                        │  h_final (B, D)  ── encoded once
                        ├─ Choice      ──> distribution over options  + confidence
                        ├─ Score       ──> distribution over levels   + confidence
                        └─ Probability ──> p ∈ [0,1]                  + confidence
                    (all read in parallel, no cross-question interaction)
```

## v1.1 (2026-12) — the complete model

The v1 port kept only `h_last` and broadcast it over the sequence. v1.1
fixes that and finishes the product path:

- **Per-token liquid core** (`mt_flash/liquid_core_v2.py`): the full
  `H_t (B,T,P,S,d)` trajectory is kept; a chunked associative scan
  (SSD/Mamba-2 style) supports arbitrary masks and input-dependent decay.
- **O(1) streaming readout** (`mt_flash/streaming.py`): running mean-pool
  or online-softmax attention; total inference memory is independent of
  the token count. This is what makes 10M-token streams practical — the
  state was already O(1), the readout was not.
- **Modern trunk**: pre-norm residual blocks, RMSNorm, optional SwiGLU
  FFN, per-token SiLU gate. No cross-token attention exists anywhere.
- **Typed decision heads**: mean-pool (measured default) or Jev-faithful
  attention-pool, ordinal cumulative-link Score head, temperature
  calibration, split-conformal prediction sets.
- **Deployment**: self-describing checkpoints, fixed-schema ONNX export,
  `/v1/systemone` service, long-context benchmark.
- **Measured 10M stream**: `d=32, 1 layer, chunk=4096` → **10,000,000
  tokens in 347.9 s** (~28.8K tok/s CPU), `state_bytes` flat at **4,292 B**
  the whole run (`state_flat=true`). The default 4.5M model's state is
  ~33 KB, still independent of T.
- **Honest boundary**: 10M is a memory/throughput proof, not an accuracy
  claim. See [`docs/LONG_CONTEXT.md`](docs/LONG_CONTEXT.md) and the
  completeness matrix in [`docs/STATUS.md`](docs/STATUS.md).

## Why it exists

The M1 repo's O-series measured three edge properties no transformer can
match: **O(1) inference state** (0.381 MB flat, 8063× smaller than a KV
cache at 1M tokens), **5 MB ONNX wake-word export**, and **CPU-only
inference** on irregular sensor streams. Jev (TypeSafe, 2026-09-15) showed
the product shape for such an engine: give up text generation, return typed
calibrated decisions in one parallel pass — 40–400× cheaper than routing
every small decision through an LLM.

O1-Flash combines the two: the Jev parallel-readout paradigm on the O(1)
liquid state, sized for the edge instead of the cloud.

## What is proven / what is not (honest)

**Structural, proven by tests in this repo:**

- **O(1) state**: carried state size depends only on architecture, never on
  input length (full forward tested to 4096 tokens; the streaming session
  holds the state flat to **10,000,000 tokens** at 4,292 B, and the M1
  repo sweeps to 1M).
- **O(1) streaming readout**: mean-pool and online-softmax accumulators
  have a fixed shape; only the current chunk is materialised
  (`tests/test_liquid_core_v2.py`).
- **Per-token recurrence**: changing the last token cannot change earlier
  outputs (causality test), and chunked streaming equals one-shot forward.
- **Question independence**: answer A is bit-identical whether B is in the
  request — no cross-question attention exists (`test_decision_heads.py`).
- **Schema-bounded outputs**: every answer is a probability vector over
  caller-defined options/levels; an out-of-schema value cannot be produced.
- **Calibrated-confidence training reference**: Brier + decision-CE
  objective with ECE reporting and post-hoc temperature scaling.
- **Conformal sets**: split-conformal coverage helper for Choice decisions
  (`mt_flash/conformal.py`).

**Not proven / still open:**

- **Accuracy on JevBench public is task-family engineering, not yet hard
  reasoning**: the base v2 20K liquid model reaches 38.33% combined on the
  official public tier, above head2b's 36.7%. Calibration cuts base ECE
  **0.380 → 0.155**. A service-level MoE (base + routing + tool + adequacy
  + five extraction experts + commerce intent expert) reaches **53.33%
  combined** (64/120), ECE **0.177**, tool_selection **6/12**, routing
  **7/12 (58.3%)**, adequacy **5/12**, extraction **13/24 (54.2%)**, intent
  **9/24 (37.5%)**. That is at the lower edge of the board's leaders
  (53–66).
- **Clean single-base retrain (P0, 2026-12-19)**: one 0.44M liquid
  checkpoint trained from scratch with the fixed CE on a 16-group
  non-public mix reaches **46.67% public (56/120)**, ECE **0.144** — +8.3
  points over the old base, inside the 45–50% P0 target — without any
  MoE. On the frozen `hard.jsonl` held-out (111 items, never used for
  training/tuning), however, it scores **35.14% (39/111)** vs uniform
  chance **33.62%**; old base and the 10-checkpoint MoE both score
  **31.53% (35/111)** (all hard items route to base). MoE-teacher
  distillation was negative (44.17% public / 34.23% hard). A follow-up
  procedural hard-style corpus (11 families, 3,960 train rows) only moved
  hard 35.14% → **36.04% (40/111)** while public fell 46.67% → 41.67%; it
  is a documented negative result, not adopted (`docs/HARDSTYLE_EXPERIMENT.md`).
  See [`docs/HELDOUT_P0.md`](docs/HELDOUT_P0.md). Any public score here is a
  development score; the 109 sealed private hard items are inaccessible.
- **Liquid vs GRU on banking77**: the controlled diagnosis in
  `docs/BASELINE_GRU.md` found the old liquid core far behind a GRU
  (17.4% vs 64.4% same readout). The v2 per-token core plus 20K
  distillation reaches **58.21%** (0.44M), still below the GRU teacher's
  78.28%; the best banking77 checkpoint remains the GRU, which is **not
  liquid**.
- **RLCD**: `calibration.py` is an open Brier+CE reference, not TypeSafe's
  unpublished method.
- **10M accuracy**: the 10M benchmark proves memory/throughput, not decision
  quality over 10M tokens.
- **Option-set generalization**: the best full-77 20K model also does well
  on random candidate subsets — **89.42% / ECE 0.028** on 4 options and
  **95.24% / ECE 0.059** on 2 options. A dedicated per-row option-set
  student was worse (56.29% on 4 options), so the full-77 model is the
  service model. `jev_service_flash.py` uses raw softmax (T=1.0) for
  subsets, not the full-77 temperature.

## Benchmarks — official JevBench harness (2026-12 update)

Measured through **Benchmark Heaven's open JevBench harness**
(`github.com/fstandhartinger/jevbench`): the model serves its own
probability distribution over the exact label set on a native
`/v1/systemone` endpoint; scoring, schema validation and latency come from
the official scorer. Public tiers: 48 easy + 72 original decisions.

| model | raw acc | ECE | p50 | Speed axis* |
|---|---|---|---|---|
| M2-2B SFT (byte-level 2B) | 35.8% | 0.34–0.50 | 0.71–0.92 s | ~56 |
| **O1-Flash decision head** (4.5M, single forward) | 27.1% | 0.41–0.43 | **16–21 ms** | **~100 (ceiling)** |
| **O1-Flash v2 20K (liquid distill, official public)** | **38.33%** | **0.155** (raw 0.38) | **14.7–21.3 ms** | **~100 (ceiling)** |
| **O1-Flash v2 routing-frozen 500 (cal)** | **39.17%** | 0.202 | 19.6 ms | **~100 (ceiling)** |
| **O1-Flash v2 MoE (base + routing expert)** | **41.67%** | **0.146** | **8.8 ms** | **~100 (ceiling)** |
| **O1-Flash v2 MoE (base + routing + tool experts)** | 43.33% | 0.119 | 22.5 ms | **~100 (ceiling)** |
| **O1-Flash v2 MoE (base + routing + tool + adequacy)** | **44.17%** | **0.103** | **9.1 ms** | **~100 (ceiling)** |
| **O1-Flash v2 MoE (+ 5 extraction experts, template-disjoint)** | **49.17%** | 0.145 | 26.0 ms | **~100 (ceiling)** |
| **O1-Flash v2 MoE (+ commerce intent expert)** | **50.83%** | 0.153 | **8.1 ms** | **~100 (ceiling)** |
| **O1-Flash v2 MoE (+ full routing expert)** | **53.33%** | 0.177 | 24.4 ms | **~100 (ceiling)** |
| **O1-Flash v2 single base (fixed CE, multi-family, 1 ckpt)** | **46.67%** | **0.144** | 26.7 ms* | **~100 (ceiling)** |

\* official formula `100 − 20·log10(p50/0.1s)`, capped at 100. The single
base p50 was measured in the CPU-only torch 2.14 environment (not the same
runtime as the older 2.11 rows).

**Frozen hard held-out (111 items, `hard.jsonl`, sha256 `89e9e6be…`):**

| model | checkpoints | hard acc | ECE | uniform chance |
|---|---|---:|---:|---:|
| old base 20K cal | 1 | 31.53% (35/111) | 0.226 | 33.62% |
| MoE system | 10 | 31.53% (35/111) | 0.226 | 33.62% |
| **single base (fixed CE)** | **1** | **35.14% (39/111)** | **0.196** | 33.62% |
| single base + MoE-teacher KL | 1 | 34.23% (38/111) | 0.163 | 33.62% |
| single base + hard-style corpus (negative) | 1 | 36.04% (40/111) | 0.117 | 33.62% |

**Honest reading:** speed and cost are solved — **8.1–26.7 ms p50** is
~6–25× faster than the board's leading systems (0.15–0.25 s). The
service-level MoE is the best in this repo on the public tier
(**53.33% combined**, above head2b's 36.7%), with ECE **0.177**,
tool_selection **6/12**, routing **7/12**, adequacy **5/12**, extraction
**13/24** and intent **9/24** — that puts it at the lower edge of the
board's leaders (53–66), still not a podium. The **single base (fixed CE)**
is the clean single-checkpoint reference at **46.67% public** (above the
old base's 38.33%) and **35.14% hard**. The hard held-out shows that
public 53.33% does **not** transfer to unseen long-context / multi-hop
tasks: all current models are at 31–35% vs 33.62% uniform chance. Public
is a development split; hard is frozen and untouched for this retrain.
Pipeline, per-item raw responses and official summaries:
[`docs/JEVBENCH_RESULTS.md`](docs/JEVBENCH_RESULTS.md),
[`docs/HELDOUT_P0.md`](docs/HELDOUT_P0.md)
+ [`results/jevbench/`](results/jevbench/).

### Local reference checkpoints (banking77, 77-way)

| checkpoint | architecture | acc | ECE (calibrated) | note |
|---|---|---|---|---|
| `checkpoints/decision_v2_gru.pt` | byte GRU 1.75M + mean-pool + linear | **78.28%** | 0.049 | best banking77 model; **not liquid** |
| `checkpoints/o1flash_banking77_200k_sched.pt` | v1 liquid 4.53M + typed heads | 40.75% | 0.127 | legacy final-state readout |
| `checkpoints/o1flash_v2_stream_banking77.pt` | v2 liquid 0.44M + streaming mean-pool | 3.67% (1.5K steps) | 0.017 | from-scratch reference; not competitive |
| `checkpoints/o1flash_v2_distill_banking77.pt` | v2 liquid 0.44M + GRU teacher distillation | 23.67% (5K steps) | 0.039 | 5K distillation reference |
| `checkpoints/o1flash_v2_distill_banking77_20k.pt` | v2 liquid 0.44M + GRU teacher distillation | **58.21%** (20K steps) | 0.062 | **best v2 liquid streaming checkpoint** |
| `checkpoints/o1flash_v2_synthetic.pt` | v2 liquid tiny + 3 typed questions | 3-question demo | — | synthetic typed-decision demo |

The v2 liquid checkpoint is a **reference artifact**, not a claim that the
liquid core beats the GRU on banking77. The controlled comparison and the
next accuracy steps are in [`docs/ACCURACY.md`](docs/ACCURACY.md),
[`docs/BASELINE_GRU.md`](docs/BASELINE_GRU.md) and
[`docs/STATUS.md`](docs/STATUS.md).

### Deployment artifacts

- `checkpoints/o1flash_v2_synthetic.pt` (1.14 MB): three typed questions,
  100% on the held-out synthetic set (dept/sev/urgent ECE 0.012/0.006/0.004).
  This is a **format/pipeline demo** — it learns the synthetic template
  markers, not open-domain semantics; use the banking77/GRU checkpoint for
  real routing.
- `checkpoints/o1flash_v2_stream_banking77.pt` (1.79 MB): `bidirectional=False`
  streaming from-scratch reference; banking77 3.67% (1.5K steps), calibrated
  ECE 0.017; state 16,640 B; p50 10 ms CPU.
- `checkpoints/o1flash_v2_distill_banking77.pt` (1.79 MB): 5K-step
  distillation reference; banking77 23.67%, ECE 0.053→0.039.
- `checkpoints/o1flash_v2_distill_banking77_20k.pt` (1.79 MB): **best v2
  liquid streaming checkpoint**; distilled from the 78.28% GRU teacher,
  banking77 **58.21%** (20K steps), ECE 0.099→0.062; streaming is
  bit-identical on the smoke example (`maxdiff 0.0`), state 16,640 B,
  p50 7.05 ms CPU. "I lost my card" → `lost_or_stolen_card` (0.952).
- `checkpoints/o1flash_v2_distill_banking77_20k_cal.pt` (1.79 MB): the
  base **service** checkpoint; same weights plus a non-public subset
  temperature (T=5.256). Official public ECE 0.380→**0.155**, accuracy
  38.33% unchanged, p50 14.7 ms; routing 0/12.
- `checkpoints/o1flash_v2_routing_frozen_500_cal.pt` (1.79 MB): frozen-
  encoder routing fine-tune + subset calibration; official public
  39.17% (47/120), ECE 0.202, routing 2/12, p50 19.6 ms.
- `checkpoints/o1flash_v2_routing_v2_frozen_1000.pt` / `..._cal.pt`
  (1.79 MB): expanded routing corpus (1,497 items) frozen fine-tune;
  routing **4/12**, ECE 0.202 standalone.
- `checkpoints/o1flash_v2_tool_expert.pt` (1.79 MB): frozen-head
  tool_selection expert (5 tools); public tool_selection **6/12** vs base
  4/12.
- `checkpoints/o1flash_v2_adequacy_expert_v2.pt` (1.79 MB):
  instruction-bound adequacy expert (reset option head, max_tok 256);
  public adequacy **5/12** vs base 4/12.
- `checkpoints/o1flash_v2_ext2_{delivery,payment,priority,shirt,day}_expert.pt`
  (5 × 1.79 MB): template-disjoint extraction experts; public extraction
  **13/24 (54.2%)** vs base 7/24. Earlier random-split extraction experts
  were a negative result (synthetic val inflated by template overlap) and
  were removed.
- `checkpoints/o1flash_v2_intent3_commerce_expert.pt` (1.79 MB):
  label-set intent expert for the 5-label e-commerce set
  (`track_order/cancel_order/change_address/report_damage/billing_question`);
  public commerce intent 1/6 → **3/6**. Assistant and primary intent
  experts were negative (2/6 vs 2/6, 3/12 vs 4/12) and were removed.
- `checkpoints/o1flash_v2_routing_v3_full.pt` (1.79 MB): **full-parameter**
  routing fine-tune (synthetic routing corpus, no replay); public routing
  **4/12 → 7/12 (58.3%)**, the biggest single-family jump so far.
- `checkpoints/o1flash_v2_single_base_scratch.pt` (1.79 MB, 0.44M): **clean
  single base** retrained from scratch with the fixed CE on 16 non-public
  label-set groups (no public/hard rows); public **46.67% (56/120)**, ECE
  **0.144**, frozen hard **35.14% (39/111)**. `--max-seq-len 16384` serves
  the full 15 KB hard states on the O(1) core. See `docs/HELDOUT_P0.md`.
- `checkpoints/o1flash_v2_single_base_teacher_ft.pt` (1.79 MB): negative
  strong-teacher experiment (MoE experts as soft targets on 6,997 trusted
  non-public rows; KL alpha 0.5). Synthetic val +0.6 macro but public
  44.17% and hard 34.23%; kept as evidence, not the default.
- `checkpoints/o1flash_v2_single_base_hardstyle.pt` (1.79 MB): negative
  procedural hard-style corpus experiment (11 families, train 3,960 /
  template-disjoint val 880). Hard 36.04% (+1 item, still near chance),
  ECE 0.117, but public 41.67% (-5.0); not the default. See
  `docs/HARDSTYLE_EXPERIMENT.md`.
- **MoE service**: base cal model + routing v3 expert + tool expert +
  adequacy expert + five extraction experts + commerce intent expert,
  selected by exact label set / instructions. Official public
  **53.33% (64/120)**, ECE **0.177**, p50 **24.4 ms**; routing 7/12,
  tool 6/12, adequacy 5/12, extraction 13/24, intent 9/24. This is the
  best combined raw score in the repo. Command:
  `python jev_service_flash.py --ckpt checkpoints/o1flash_v2_distill_banking77_20k_cal.pt --routing-ckpt checkpoints/o1flash_v2_routing_v3_full.pt --expert checkpoints/o1flash_v2_tool_expert.pt --expert checkpoints/o1flash_v2_adequacy_expert_v2.pt --expert checkpoints/o1flash_v2_ext2_delivery_expert.pt --expert checkpoints/o1flash_v2_ext2_payment_expert.pt --expert checkpoints/o1flash_v2_ext2_priority_expert.pt --expert checkpoints/o1flash_v2_ext2_shirt_expert.pt --expert checkpoints/o1flash_v2_ext2_day_expert.pt --expert checkpoints/o1flash_v2_intent3_commerce_expert.pt`.
- `checkpoints/o1flash_v2_stream_banking77.onnx` (0.35 MB graph +
  0.93 MB external weights): fixed 77-intent schema; PyTorch/ONNX max
  probability diff 2.0e-08, same argmax.
- `checkpoints/o1flash_v2_distill_banking77_20k.onnx` (+ `.onnx.data`):
  the 58.21% v2 liquid model in the same fixed schema; parity
  `max_abs_diff 1.28e-6`, same argmax.
- `checkpoints/decision_v2_gru.pt` (7.0 MB): the best banking77 model
  (78.28%), but it is a GRU, not the liquid core.

**Historical v1 follow-ups (2026-10, superseded by the v2 MoE above)**:
**three honest negatives** (same harness): a
20k-step warm-started head *overfits our distribution* (train-side val
0.50→0.61 but official 36.7%→33.3%); swapping to the SFT core does not
help (35.0%); swapping the corpus to real data (CLINC150+MNLI+SST-2, 21.8k)
*loses family coverage* (28.5% — `tool_selection`/`routing` fall to 0/12).
The binding constraint is **task-family and label-convention coverage**,
not step count, core, or the real-vs-synthetic axis. Head2b (v1 corpus, 8k
steps, base core) stays the best configuration.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q          # 43 tests, ~2 min CPU

# smoke: one state, three typed questions, one parallel pass
python -m mt_flash.smoke

# train the v2 liquid decision model on banking77 (CPU reference)
python -m benchmarks.train_o1flash --steps 6000 --d-model 256 --n-layers 4

# evaluate a checkpoint (accuracy, ECE, state bytes, latency)
python -m benchmarks.eval_o1flash --ckpt checkpoints/o1flash_v2_distill_banking77_20k_cal.pt

# 10M-token stream: state + readout stay flat (memory proof)
python -m benchmarks.long_context --tokens 10000000 --chunk 4096 \
    --d-model 32 --n-layers 1 --no-hybrid

# serve the best official MoE (53.33%, 64/120)
python jev_service_flash.py \
    --ckpt checkpoints/o1flash_v2_distill_banking77_20k_cal.pt \
    --routing-ckpt checkpoints/o1flash_v2_routing_v3_full.pt \
    --expert checkpoints/o1flash_v2_tool_expert.pt \
    --expert checkpoints/o1flash_v2_adequacy_expert_v2.pt \
    --expert checkpoints/o1flash_v2_ext2_delivery_expert.pt \
    --expert checkpoints/o1flash_v2_ext2_payment_expert.pt \
    --expert checkpoints/o1flash_v2_ext2_priority_expert.pt \
    --expert checkpoints/o1flash_v2_ext2_shirt_expert.pt \
    --expert checkpoints/o1flash_v2_ext2_day_expert.pt \
    --expert checkpoints/o1flash_v2_intent3_commerce_expert.pt

# clean single-checkpoint base (public 46.67%, frozen hard 35.14%)
python jev_service_flash.py \
    --ckpt checkpoints/o1flash_v2_single_base_scratch.pt \
    --max-seq-len 16384
```

```python
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion, ProbabilityQuestion, ScoreQuestion

m = O1Flash()
resp = m.decide(
    "Server down since 03:12; 400 tickets in the infra queue.",
    [
        ChoiceQuestion(id="route", options=("billing", "infra", "other")),
        ScoreQuestion(id="sev", levels=("low", "mid", "high")),
        ProbabilityQuestion(id="escalate", prompt="needs escalation now"),
    ],
)
print(resp.to_dict())
```

## Design

The Jev-parallel mapping and every architectural decision are documented in
[DESIGN.md](DESIGN.md). Lineage: the liquid core is the standalone port of
M1's `mt_lnn/mt_lnn_v2.py` (MTLNNLayerV2) and `mt_lnn/arr.py`
(MTRecurrentMixer, attention-free). Sequential scan here (O(T) compute,
O(1) state); the Blelloch parallel-scan path is a documented optimisation.

## Repository boundaries

- [everest-an/M1](https://github.com/everest-an/M1) — the M1 model core
  (private). The O-series ARR and liquid math live there.
- [AwareLiquid/M2](https://github.com/AwareLiquid/M2) — experimental
  architecture (DPO/GRPO references).
- **AwareLiquid/O1-Flash (this repo)** — the standalone edge decision model.
- [AwareLiquid/AwareLiquid-World](https://github.com/AwareLiquid/AwareLiquid-World) —
  JEPA world-model line.

## License

MIT — see [LICENSE](LICENSE).
