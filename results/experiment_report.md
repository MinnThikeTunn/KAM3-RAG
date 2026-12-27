# KAM³-RAG Experimental Report

Generated automatically via `kam3-rag report` from saved experiment artifacts.
Reports all baselines, ablations, negative results, costs, and statistical tests transparently.

## 1. Main Benchmark — HotpotQA (Test Set)

- **Base LLM:** `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f17`, 4-bit NF4)
- **Test Size:** 200 questions | **Corpus Units:** 6000 | **Leiden Clusters:** 159 (modularity `0.9441`)

| Policy | Seeds | EM (mean±std) | F1 (mean±std) | EvRecall | RetRate | Avg InTok | Latency (s/q) | Train (s) | Alloc Evals | Freshness* | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_conventional_rag` | 1 | 0.4100 | 0.5845 | 0.8725 | 1.00 | 630 | 0.626 | 0.0 | 6000 | 0.667 | **0.3453** |
| `B2_parametric_only` | 1 | 0.3400 | 0.5012 | 0.6750 | 0.79 | 514 | 0.743 | 329.3 | 6000 | 0.756 | **0.2682** |
| `B3_naive_hybrid` | 1 | 0.4050 | 0.5630 | 0.8725 | 1.00 | 630 | 0.841 | 336.5 | 6000 | 0.689 | **0.2840** |
| `B4_frequency_based` | 1 | 0.4100 | 0.5544 | 0.7725 | 0.90 | 574 | 0.755 | 335.6 | 6000 | 0.689 | **0.2806** |
| `B_retconf` | 1 | 0.4150 | 0.5692 | 0.8725 | 1.00 | 630 | 0.815 | 338.0 | 6000 | N/A | **0.2796** |
| `B_allot_corpus_only` | 1 | 0.4450 | 0.5889 | 0.8725 | 1.00 | 630 | 0.844 | 330.9 | 6000 | 0.667 | **0.2890** |
| `B_allot` | 3 | 0.4550±0.0050 | 0.6184±0.0072 | 0.8725 | 1.00 | 632 | 0.804 | 803.7 | 6000 | 0.622 | **0.2472** |
| `A8_cluster_only` | 1 | 0.4150 | 0.5864 | 0.8675 | 0.99 | 627 | 0.865 | 334.7 | 159 | 0.667 | **0.3528** |
| `B_fact_only` | 1 | 0.3700 | 0.5231 | 0.7950 | 0.92 | 584 | 0.809 | 336.5 | 6000 | N/A | **0.2542** |
| `B5_kam3_rag_corpus_only` | 1 | 0.4150 | 0.5746 | 0.8625 | 0.99 | 625 | 0.815 | 334.1 | 1353 | 0.644 | **0.3340** |
| `B5_kam3_rag` | 3 | 0.4517±0.0144 | 0.5989±0.0016 | 0.8725 | 1.00 | 632 | 0.803 | 787.8 | 3413 | 0.667 | **0.2824** |

*Freshness is taken from the simulated controlled longitudinal update experiment (Section 4).*

### 1.1 Statistical Significance Tests (HotpotQA, `seed=42`, `B5_kam3_rag` vs. Competitors)

| Comparator | ΔF1 (KAM³-RAG − Base) | 95% Bootstrap CI | Perm p (F1) | McNemar p (EM) |
|---|---:|---|---:|---:|
| `B_allot` | -0.0243 | [-0.0582, +0.0075] | 0.1326 | 1.0000 |
| `B_allot_corpus_only` | +0.0111 | [-0.0275, +0.0500] | 0.5731 | 0.6900 |
| `B1_conventional_rag` | +0.0155 | [-0.0152, +0.0461] | 0.3249 | 0.0414 |
| `B2_parametric_only` | +0.0988 | [+0.0556, +0.1438] | 0.0002 | 0.0000 |
| `B3_naive_hybrid` | +0.0371 | [+0.0033, +0.0711] | 0.0288 | 0.0266 |
| `B4_frequency_based` | +0.0457 | [+0.0011, +0.0928] | 0.0460 | 0.1214 |
| `B_retconf` | +0.0308 | [-0.0185, +0.0771] | 0.1874 | 0.1877 |
| `A8_cluster_only` | +0.0137 | [-0.0159, +0.0444] | 0.3737 | 0.0636 |
| `B_fact_only` | +0.0770 | [+0.0351, +0.1211] | 0.0002 | 0.0021 |
| `B5_kam3_rag_corpus_only` | +0.0254 | [-0.0062, +0.0592] | 0.1420 | 0.0784 |

### 1.2 Six-Factor Diagnostics & Stability vs. Volatility Check

- **Stability–Volatility Pearson r:** `-0.4053` (Spearman `-0.265`, distinct=`True`)

| Factor | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| `reusability` | 0.2224 | 0.0575 | 0.0227 | 0.7769 |
| `cohesion` | 0.4193 | 0.1334 | 0.3138 | 0.9368 |
| `stability` | 0.6792 | 0.1698 | 0.1003 | 0.9500 |
| `volatility` | 0.0878 | 0.1986 | 0.0000 | 0.7769 |
| `traceability` | 0.5654 | 0.1159 | 0.1661 | 0.9249 |
| `change_impact` | 0.0714 | 0.0452 | 0.0037 | 1.0000 |

## 2. Ablation Studies — HotpotQA (A0–A8 + K-Means vs. Leiden)

| Variant | EM | F1 | ΔF1 vs. A0 | EvRecall | RetRate | Alloc Evals | Overrides | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_full_kam3` | 0.4250 | 0.5790 | +0.0000 | 0.8625 | 0.99 | 1353 | 615 | 127.4 |
| `A1_no_reusability` | 0.4250 | 0.5775 | -0.0015 | 0.8625 | 0.99 | 1353 | 608 | 132.8 |
| `A2_no_cohesion` | 0.4250 | 0.5716 | -0.0074 | 0.8625 | 0.99 | 1353 | 667 | 133.7 |
| `A3_no_stability` | 0.4200 | 0.5767 | -0.0023 | 0.8625 | 0.99 | 1353 | 597 | 133.8 |
| `A4_no_volatility` | 0.4200 | 0.5713 | -0.0077 | 0.8425 | 0.97 | 993 | 484 | 136.1 |
| `A5_no_traceability` | 0.3950 | 0.5578 | -0.0212 | 0.8450 | 0.96 | 1053 | 275 | 133.9 |
| `A6_no_change_impact` | 0.4150 | 0.5722 | -0.0068 | 0.8625 | 0.99 | 1353 | 522 | 133.1 |
| `A7_no_stability_volatility` | 0.4100 | 0.5684 | -0.0106 | 0.8475 | 0.97 | 993 | 503 | 132.2 |
| `A8_cluster_only` | 0.4200 | 0.5881 | +0.0091 | 0.8675 | 0.99 | 159 | 0 | 134.5 |
| `A_kmeans_clustering` | 0.4350 | 0.5932 | +0.0142 | 0.8400 | 0.96 | 2008 | 653 | 134.6 |

## 3. Cross-Dataset Generalization — 2WikiMultiHopQA (Frozen HotpotQA Policy)

- **Test Size:** 200 questions | **Corpus Units:** 6000 | **Leiden Clusters:** 119 (modularity `0.8468`)

| Policy | EM | F1 | EvRecall | RetRate | Avg InTok | Latency (s/q) | Train (s) | Alloc Evals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_conventional_rag` | 0.2400 | 0.3836 | 0.6950 | 1.00 | 633 | 0.625 | 0.0 | 6000 |
| `B4_frequency_based` | 0.2550 | 0.3833 | 0.6950 | 1.00 | 633 | 0.811 | 305.0 | 6000 |
| `B_allot` | 0.2550 | 0.3807 | 0.6950 | 1.00 | 633 | 0.832 | 305.6 | 6000 |
| `A8_cluster_only` | 0.2650 | 0.4017 | 0.6950 | 1.00 | 633 | 0.809 | 299.4 | 119 |
| `B5_kam3_rag` | 0.3050 | 0.4133 | 0.6950 | 1.00 | 633 | 0.803 | 308.8 | 3618 |

### 3.1 Simulated Longitudinal Updates — 2WikiMultiHopQA (t = 0 → 3)

| System | Invalidation | Freshness | Stale Rate | Updated EM | Updated F1 | Ret ΔF1 | Fallback | Prop (ms/fact) | Invalidated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_conventional_rag` | `False` | **0.6222** | 0.3778 | 0.0000 | 0.0259 | +0.0000 | 0.000 | 1.58 | 0 |
| `B_allot` | `False` | **0.6000** | 0.4000 | 0.0000 | 0.0259 | +0.0000 | 0.000 | 1.64 | 0 |
| `A8_cluster_only` | `True` | **0.6222** | 0.3778 | 0.0000 | 0.0259 | +0.0000 | 0.067 | 1.73 | 12 |
| `B5_kam3_rag` | `True` | **0.6000** | 0.4000 | 0.0000 | 0.0259 | +0.0000 | 0.200 | 1.70 | 11 |

## 4. Controlled Simulated Longitudinal Updates (HotpotQA, t = 0 → 3)

> **Disclosure:** Explicitly simulated counterfactual edits (45 changed facts across 3 steps, 60 unaffected retention queries).

| System | Invalidation | Freshness | Stale Rate | Updated EM | Updated F1 | Ret ΔF1 | Fallback Rate | Prop (ms/fact) | Invalidated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_conventional_rag` | `False` | **0.6667** | 0.3333 | 0.1333 | 0.1630 | +0.0015 | 0.000 | 1.66 | 0 |
| `B2_parametric_only` | `False` | **0.7556** | 0.2444 | 0.1111 | 0.1407 | +0.0000 | 0.000 | 1.76 | 0 |
| `B3_naive_hybrid` | `False` | **0.6889** | 0.3111 | 0.1333 | 0.1630 | +0.0000 | 0.000 | 1.84 | 0 |
| `B4_frequency_based` | `False` | **0.6889** | 0.3111 | 0.1333 | 0.1333 | +0.0000 | 0.000 | 1.79 | 0 |
| `B_allot_corpus_only` | `False` | **0.6667** | 0.3333 | 0.1556 | 0.1556 | +0.0000 | 0.000 | 1.60 | 0 |
| `A8_cluster_only` | `True` | **0.6667** | 0.3333 | 0.1333 | 0.1630 | +0.0015 | 0.133 | 1.85 | 18 |
| `B5_kam3_no_invalidation` | `False` | **0.6444** | 0.3556 | 0.0889 | 0.1037 | +0.0015 | 0.000 | 1.48 | 0 |
| `B5_kam3_rag_corpus_only` | `True` | **0.6444** | 0.3556 | 0.1111 | 0.1407 | +0.0015 | 0.267 | 1.68 | 28 |
| `B5_kam3_rag` | `True` | **0.6667** | 0.3333 | 0.1333 | 0.1630 | +0.0015 | 0.444 | 1.90 | 40 |
| `B_allot` | `False` | **0.6222** | 0.3778 | 0.1333 | 0.1482 | +0.0000 | 0.000 | 2.26 | 0 |

