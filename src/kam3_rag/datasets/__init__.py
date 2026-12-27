"""Dataset adapters and split/leakage utilities for KAM³-RAG."""

from kam3_rag.datasets.base import DatasetAdapter, HotpotQAAdapter, Wiki2Adapter, get_adapter

__all__ = ["DatasetAdapter", "HotpotQAAdapter", "Wiki2Adapter", "get_adapter"]
