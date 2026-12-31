# EgoBlind — Part 1: Experiment Results Summary

Consolidated record of all Part 1 experiments (judge calibration, causal frame sampling at `N=1`, `N=8`, and `N=16`, latency audit, Oracle Router headroom, and error analysis).

---

## 1. Frozen Experimental Setup & Strict Alignment

- **Backbone**: `Qwen/Qwen2.5-VL-7B-Instruct` in pure BF16, zero-shot / training-free, greedy decoding (`do_sample=False`, `max_new_tokens=64`).
- **Visual resolution (iso-condition)**: `min_pixels=3136`, `max_pixels=151200` across all strategies and budgets.
- **Prompt**: Official EgoBlind Table 12 blind-aware prompt.
- **Causality & ordering**: Strict `t <= t_Q`, frames sorted in strictly ascending chronological order.
- **Judge**: `gemini-3.8-flash` on Vertex AI (`egoblind-mva`), verbatim Table 14 rubric.
- **Strict alignment**: `344` common questions across all 11 runs (out of `345` rows in `eval_subset.csv`; `v_01306_2` missing in multi-frame runs). Keyed by `(question_id, video_id, question)` so the **2 duplicate `(video_id, question)` pairs** (`v_01556_1`/`v_01556_4` and `v_01571_1`/`v_01571_6`) at distinct `t_q` are preserved (`342` unique `(video_id, question)` pairs).
- **Category breakdown (`N=344`)**: Navigation `196`, Safety Warnings `99`, Information Reading `37` (Top-3 = `332`), Other Resources `6`, Tool Use `4`, Social Communication `2`.

---

## 2. Human vs Gemini Judge Calibration (Phase 2.1)

Blind manual annotation of **50/50** stratified items across `hybrid`, `topk_spaced`, and `uniform`:

| Metric | Value |
|---|---:|
| Raw Agreement (Human vs Gemini) | **90.0%** (45/50) |
| Cohen's Kappa ($\kappa$) | **0.800** (substantial–almost perfect) |
| Gemini False Positive Rate (`Gemini=yes`, `Human=no`) | **4.5%** (1/22) |
| Gemini False Negative Rate (`Gemini=no`, `Human=yes`) | **14.3%** (4/28) |

- **Takeaway**: `gemini-3.8-flash` is reliable and slightly conservative (more FN than FP). **KEEP** as frozen judge for all subsequent phases.

---

## 3. Iso-Budget Accuracy Results (`N=344` Aligned Questions)

### 3.1 Single-Frame Reference (`N=1`) & Budget `N=8`

| Method | Global | Top-3 | Navigation | Safety Warnings | Info Reading | Avg Score | vs Uniform N=8 (S/B, p) | vs Q-Frame (S/B, p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Single Frame at tQ (Q-Frame, N=1)` | **58.14%** | **56.93%** | 48.47% | **70.71%** | **64.86%** | 2.97 | 51/41 (p=0.348) | — |
| `Uniform Sampling (N=8)` | 55.23% | 55.12% | 47.96% | 67.68% | 59.46% | 2.96 | — | 41/51 (p=0.348) |
| `Oxford Top-K (N=8)` | 51.74% | 51.81% | 45.41% | 63.64% | 54.05% | 2.79 | 18/30 (p=0.111) | 40/62 (p=0.037) |
| `Top-K Spaced (N=8)` | 54.94% | 55.12% | 47.45% | 66.67% | 64.86% | 2.90 | 25/26 (p=1.000) | 42/53 (p=0.305) |
| `Hybrid 6+2 (N=8)` | **56.98%** | **56.63%** | **51.53%** | 64.65% | 62.16% | **2.98** | 25/19 (p=0.451) | 42/46 (p=0.749) |
| `Adaptive (N=8)` | 56.40% | 56.02% | 49.49% | 65.66% | 64.86% | 2.94 | 26/22 (p=0.666) | 36/42 (p=0.572) |

### 3.2 Budget `N=16`

| Method | Global | Top-3 | Navigation | Safety Warnings | Info Reading | Avg Score | vs Uniform N=16 (S/B, p) | vs Q-Frame (S/B, p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Uniform Sampling (N=16)` | 56.10% | 56.33% | 47.96% | 68.69% | **67.57%** | 2.96 | — | 41/48 (p=0.525) |
| `Oxford Top-K (N=16)` | 55.23% | 55.42% | 48.47% | 66.67% | 62.16% | 2.89 | 12/15 (p=0.701) | 42/52 (p=0.353) |
| `Top-K Spaced (N=16)` | **57.85%** | **58.13%** | **49.49%** | **72.73%** | 64.86% | **3.01** | 16/10 (p=0.327) | 42/43 (p=1.000) |
| `Hybrid 12+4 (N=16)` | 54.94% | 55.12% | 47.45% | 67.68% | 62.16% | 2.89 | 8/12 (p=0.503) | 39/50 (p=0.289) |
| `Adaptive (N=16)` | 55.23% | 55.42% | 49.49% | 63.64% | 64.86% | 2.89 | 10/13 (p=0.678) | 38/48 (p=0.332) |

---

## 4. Latency & Verbosity Audit

| Method | Mean (s) | Median (s) | P90 (s) | Mean Words | r(lat, chars) |
|---|---:|---:|---:|---:|---:|
| `Single Frame at tQ (Q-Frame, N=1)` | 2.152 | 1.932 | 3.917 | 29.04 | 0.989 |
| `Uniform Sampling (N=8)` | 1.493 | 1.400 | 2.089 | 9.33 | 0.963 |
| `Uniform Sampling (N=16)` | 2.133 | 2.087 | 2.673 | 7.43 | 0.626 |

- **Key finding**: `Q-Frame (N=1)` is slower than `Uniform (N=8)` because Qwen generates ~3× longer answers on a single image (`29.0` vs `9.3` words; `r = 0.989` with output length).

---

## 5. Theoretical Oracle Router Headroom & 102 Common Failures

| Oracle Pair / Trio | Global Oracle | Best Single | Headroom | Both OK | Q-Frame Only | Multi-Frame Only | Both Wrong (Common Failures) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q-Frame (N=1)` + `Hybrid 6+2 (N=8)` | **70.35%** | 58.14% | **+12.21 pp** | 154 | 46 | 42 | **102 (29.65%)** |
| `Q-Frame (N=1)` + `Top-K Spaced (N=16)` | **70.35%** | 58.14% | **+12.21 pp** | 157 | 43 | 42 | **102 (29.65%)** |
| `Q-Frame (N=1)` + `Uniform (N=8)` | 70.06% | 58.14% | +11.92 pp | 149 | 51 | 41 | 103 (29.94%) |
| Trio (`Q-Frame` + `Hybrid N=8` + `Top-K Spaced N=16`) | **73.55%** | 58.14% | **+15.41 pp** | 143* | 32 | 53 | **91 (26.45%)** |

---

## 6. What Worked, What Did Not, and Conclusions

- **What worked**:
  - `Single Frame at tQ (Q-Frame, N=1)` is a remarkably strong baseline (**58.14%** global, **70.71%** Safety Warnings).
  - Among multi-frame selectors, **`Hybrid 6+2 (N=8)`** leads at `N=8` (**56.98%** global, **51.53%** Navigation — +3.06 pp over Q-Frame) and **`Top-K Spaced (N=16)`** leads at `N=16` (**57.85%** global, **72.73%** Safety Warnings).
  - Strong complementarity between `Q-Frame` and multi-frame history: **+12.21 pp Oracle headroom** (88–95 discriminant cases where one succeeds and the other fails).
- **What did not work**:
  - Pure `Oxford Top-K` collapses due to temporal clustering (significantly worse than `Q-Frame` at `N=8`, `p = 0.037`).
  - No single fixed multi-frame strategy beats `Q-Frame (N=1)` globally in isolation.
  - **102 common failures (29.65%)** fail on both `Q-Frame` and `Hybrid 6+2`, capping any pure sampling router at **70.35%**.
- **Conclusion / Direction for Part 2**:
  - Keep `Q-Frame (N=1)`, `Hybrid 6+2 (N=8)`, and `Top-K Spaced (N=16)` as core Part 1 baselines (**GO**).
  - Attack the two distinct error sources in Part 2: (a) routing between `Q-Frame` and multi-frame history to capture the +12.21 pp Oracle headroom, and (b) inference-time reasoning/grounding interventions to rescue the 102 common failures.
