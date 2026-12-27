#!/usr/bin/env bash
# Reproduce KAM³-RAG HotpotQA main benchmark, ablations, updates, and report.
set -euo pipefail

SEEDS="${SEEDS:-42,43,44}"

kam3-rag check --require-gpu --dataset hotpotqa
kam3-rag run --dataset hotpotqa --suite main --seeds "$SEEDS"
kam3-rag run --dataset hotpotqa --suite ablation --seeds 42
kam3-rag updates --dataset hotpotqa --seed 42
kam3-rag report
