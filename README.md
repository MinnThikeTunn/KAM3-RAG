<h1 align="center">KAM³-RAG</h1>
<p align="center">
  <strong>Knowledge Allocation and Memory Coordination for Retrieval-Augmented Generation</strong>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/License-Apache%202.0-34A853" alt="Apache 2.0">
</p>

**KAM³-RAG** coordinates **Parametric (`P`)**, **Non-Parametric (`N`)**, and **Hybrid (`H`)** memory over a shared 4-bit LLM (`Qwen/Qwen3-4B-Instruct-2507`) and dense retriever (`BAAI/bge-small-en-v1.5`). Instead of keeping all knowledge external or evaluating every fact independently, it clusters related knowledge units with Leiden community detection, scores six operationally distinct lifecycle factors with `p80` conservative aggregation, assigns cluster defaults with selective fact-level exceptions under an equal budget, internalizes `P`/`H` knowledge via format-aligned QLoRA, gates updates with acquisition/retention checks, and routes queries through a versioned SQLite allocation registry.

---

## Architecture

<p align="center">
  <img src="paper_figures/fig1_architecture.png" alt="KAM³-RAG Architecture" width="100%">
</p>

<details>
<summary>Text diagram</summary>

```text
Offline Ingestion & Allocation                       Online Query Routing
──────────────────────────────                       ────────────────────
Documents -> Units -> Knowledge Clustering           User Query -> Top-k Retrieval
                    (Leiden Graph)                                    |
                        |                                             v
                        v                            SQLite Allocation Registry Lookup
              Six-Factor Evaluation                  (full top-k stale check -> N)
         (R, C, S, V, T, D; p80 agg)                         /        |        \
                        |                                   P         N         H
                        v                             (safe-P     (adapter  (adapter +
           Hierarchical Allocation                     gated)     disabled)  evidence)
           (cluster defaults + exc)
                  /            \
                 N            P / H -> Parametric Internalization
                 |                     (Format-Aligned QLoRA)
                 |                            |
                 |                     Adapter Validation Gate
                 |                     (acq / retention / time)
                 +---------> Allocation Registry <---------+
```

</details>

---

## Quickstart & Zero-GPU Demo

Install the lightweight core package and run the deterministic synthetic demo (no GPU, downloads, or credentials required):

```bash
pip install -e .
kam3-rag demo --output runs/demo
kam3-rag check
```

For full GPU benchmarking and Colab experiments:

```bash
pip install -e ".[gpu]"
cp .env.example .env   # optional: HF_TOKEN, KAM3_RAG_RUNS_DIR, KAM3_RAG_CACHE_DIR
```

---

## Reproducing Paper Results

```bash
# 1. Prepare deterministic train/val/test splits with zero ID/question leakage
kam3-rag setup --dataset all --seed 42

# 2. Verify environment, GPU, packages, and splits
kam3-rag check --require-gpu --dataset hotpotqa

# 3. Preview any run without loading models
kam3-rag run --dataset hotpotqa --suite main --seeds 42,43,44 --dry-run

# 4. Run full suites (or use scripts/run_hotpotqa.sh & scripts/run_2wiki.sh)
kam3-rag run --dataset hotpotqa --suite main --seeds 42,43,44
kam3-rag run --dataset hotpotqa --suite ablation --seeds 42
kam3-rag updates --dataset hotpotqa --seed 42

# Cross-dataset transfer with frozen HotpotQA policy (zero test re-tuning)
kam3-rag run --dataset 2wikimultihopqa --suite cross --seeds 42 \
  --frozen-policy runs/hotpotqa_main/frozen_policy.json
kam3-rag updates --dataset 2wikimultihopqa --seed 42 \
  --frozen-policy runs/hotpotqa_main/frozen_policy.json

# 5. Aggregate tables, statistical tests, and failure taxonomy
kam3-rag report
```

Interrupted runs resume safely via atomic `.kam3_complete` markers and `run_identity.json` guards (use `--no-resume` or a new `--output-dir` to restart cleanly).

---

## Summary of Key Results

All experiments use `Qwen/Qwen3-4B-Instruct-2507` (4-bit NF4), `BAAI/bge-small-en-v1.5`, `6,000` corpus units, `top_k = 5`, and an equal `35%` internalization budget (`2,100` units). Full tables, p-values, factor correlations, and failure taxonomy live in [results/experiment_report.md](results/experiment_report.md) and [results/summary_tables.csv](results/summary_tables.csv).

### HotpotQA (Test, n = 200)

| Policy | Seeds | EM (mean±std) | F1 (mean±std) | Alloc Evals | Freshness (t=3)* | Updated F1* | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_conventional_rag` | 1 | 0.4100 | 0.5845 | 6,000 | 0.6667 | 0.1630 | 0.3181 |
| `B4_frequency_based` | 1 | 0.4100 | 0.5544 | 6,000 | 0.6889 | 0.1333 | 0.2770 |
| `B_fact_only` | 1 | 0.3700 | 0.5231 | 6,000 | 0.7000 | — | 0.2678 |
| `A8_cluster_only` | 1 | 0.4150 | 0.5864 | **159 (-97.4%)** | 0.6667 | 0.1630 | **0.3536** |
| `B_allot` | 3 | `0.4550±0.0050` | **`0.6184±0.0072`** | 6,000 | 0.6222 | 0.1482 | 0.2401 |
| **`B5_kam3_rag`** | 3 | `0.4517±0.0144` | `0.5989±0.0016` | **3,413 (-43.1%)** | **0.6667** | **0.1630** | **0.2753** |

*\*Simulated controlled counterfactual edits (`t = 0 -> 3`, 45 changed facts, 60 unaffected retention queries). Registry invalidation runs in ~1.9 ms/fact with zero forgetting (`Ret ΔF1 = +0.0015`).*

### 2WikiMultiHopQA Cross-Dataset (Frozen Policy, Test, n = 200)

| Policy | EM | F1 | EvRecall | Alloc Evals |
|---|---:|---:|---:|---:|
| `B1_conventional_rag` | 0.2400 | 0.3836 | 0.6950 | 6,000 |
| `B4_frequency_based` | 0.2550 | 0.3833 | 0.6950 | 6,000 |
| `B_allot` | 0.2550 | 0.3807 | 0.6950 | 6,000 |
| `A8_cluster_only` | 0.2650 | 0.4017 | 0.6950 | **119 (-98.0%)** |
| **`B5_kam3_rag`** | **0.3050** | **0.4133** | 0.6950 | **3,618 (-39.7%)** |

---

## Repository Structure

```text
.
├── configs/                 # Frozen experiment.yaml and compute.yaml
├── data/manifests/          # Deterministic sample_ids.json manifests
├── results/                 # Compact summary report, CSV, and failure taxonomy
├── scripts/                 # One-command launchers & Colab helpers
├── src/kam3_rag/
│   ├── config.py            # Portable .env & path resolution
│   ├── preflight.py         # Readiness checks
│   ├── demo.py              # Zero-GPU synthetic demo
│   ├── core/                # Clustering, 6-factor eval, allocation, QLoRA, validation, registry/router, updates, metrics
│   ├── datasets/            # DatasetAdapter protocol + HotpotQA / 2Wiki adapters
│   └── cli/                 # Unified `kam3-rag` CLI (setup/check/demo/run/updates/report)
└── tests/                   # Fast CPU invariant & contract test suite
```

Raw run outputs (`runs/`), model caches, checkpoints, and adapters are gitignored.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

---

## Citation

```bibtex
@misc{kam3rag2026,
  title  = {KAM$^3$-RAG: Knowledge Allocation and Memory Coordination for Retrieval-Augmented Generation},
  author = {KAM$^3$-RAG Authors},
  year   = {2026}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
