#!/usr/bin/env bash
# Reproduce KAM³-RAG cross-dataset generalization on 2WikiMultiHopQA (frozen HotpotQA policy).
set -euo pipefail

FROZEN_POLICY="${FROZEN_POLICY:-runs/hotpotqa_main/frozen_policy.json}"

kam3-rag check --require-gpu --dataset 2wikimultihopqa
kam3-rag run --dataset 2wikimultihopqa --suite cross --seeds 42 --frozen-policy "$FROZEN_POLICY"
kam3-rag updates --dataset 2wikimultihopqa --seed 42 --frozen-policy "$FROZEN_POLICY"
kam3-rag report
