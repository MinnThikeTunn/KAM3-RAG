"""DatasetAdapter protocol and concrete adapters for HotpotQA & 2WikiMultiHopQA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from kam3_rag.core.corpus import load_jsonl
from kam3_rag.datasets.loader import prepare_2wikimultihopqa, prepare_hotpotqa


@runtime_checkable
class DatasetAdapter(Protocol):
    """Minimal contract every multi-hop QA benchmark adapter implements."""

    name: str

    def prepare(
        self, out_dir: Path, *, n_train: int = 3000, n_val: int = 500, n_test: int = 500, seed: int = 42
    ) -> dict[str, Any]:
        ...

    def load_splits(
        self, data_dir: Path, *, val_size: int | None = None, test_size: int | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        ...


class _BaseQAAdapter:
    name: str = ""

    def load_splits(
        self, data_dir: Path, *, val_size: int | None = None, test_size: int | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        split_dir = data_dir / "processed" / self.name
        if not (split_dir / "train.jsonl").is_file():
            raise FileNotFoundError(
                f"Prepared splits not found at {split_dir}. Run: kam3-rag setup --dataset {self.name}"
            )
        return (
            load_jsonl(split_dir / "train.jsonl"),
            load_jsonl(split_dir / "val.jsonl", limit=val_size),
            load_jsonl(split_dir / "test.jsonl", limit=test_size),
        )


class HotpotQAAdapter(_BaseQAAdapter):
    name = "hotpotqa"

    def prepare(
        self, out_dir: Path, *, n_train: int = 3000, n_val: int = 500, n_test: int = 500, seed: int = 42
    ) -> dict[str, Any]:
        return prepare_hotpotqa(out_dir=out_dir, n_train=n_train, n_val=n_val, n_test=n_test, seed=seed)


class Wiki2Adapter(_BaseQAAdapter):
    name = "2wikimultihopqa"

    def prepare(
        self, out_dir: Path, *, n_train: int = 3000, n_val: int = 500, n_test: int = 500, seed: int = 42
    ) -> dict[str, Any]:
        return prepare_2wikimultihopqa(out_dir=out_dir, n_train=n_train, n_val=n_val, n_test=n_test, seed=seed)


_ADAPTERS: dict[str, DatasetAdapter] = {
    "hotpotqa": HotpotQAAdapter(),
    "2wikimultihopqa": Wiki2Adapter(),
}


def get_adapter(dataset_name: str) -> DatasetAdapter:
    key = dataset_name.strip().lower()
    if key not in _ADAPTERS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Supported: {sorted(_ADAPTERS)}")
    return _ADAPTERS[key]
