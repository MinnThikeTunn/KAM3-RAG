"""Core data schemas for KAM³-RAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

MemoryConfig = Literal["P", "N", "H"]
ActivationStatus = Literal["pending", "active", "stale", "rejected", "superseded"]


@dataclass
class KnowledgeUnit:
    """Atomic normalized knowledge unit f_i = (id_i, x_i, p_i, t_i, v_i, R_i)."""

    unit_id: str
    title: str
    text: str
    dataset: str
    source_doc_id: str
    sentences: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    timestamp: int = 0
    version: int = 1
    # Governance & provenance metadata
    has_provenance: bool = True
    permitted: bool = True
    has_contradiction: bool = False
    # Intrinsic stability cue (distinct from observed update volatility)
    intrinsic_stability: float = 0.70
    # Source verification / citation sensitivity requirement
    traceability_req: float = 0.30
    # Historical update events (timestamps when text changed)
    update_history: list[int] = field(default_factory=list)
    # Observed usage counts strictly from train queries (zero val/test leakage)
    train_hit_count: int = 0
    # Average retrieval confidence margin observed on train queries (lower = harder)
    train_avg_top_score: float = 0.50
    train_avg_margin: float = 0.05
    # Assigned cluster id (populated by knowledge clustering)
    cluster_id: str = ""
    # Optional metadata for audit
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeCluster:
    """Semantically and relationally cohesive cluster C_j of KnowledgeUnits."""

    cluster_id: str
    unit_ids: list[str]
    cohesion: float = 0.0
    internal_density: float = 0.0
    mean_semantic_sim: float = 0.0
    edge_count: int = 0
    is_singleton: bool = False
    has_contradiction: bool = False
    method: str = "leiden"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactorScores:
    """Normalized six-factor vector s_i = (R, C, S, V, T, D) in [0, 1]^6."""

    reusability: float = 0.0
    cohesion: float = 0.0
    stability: float = 0.0
    volatility: float = 0.0
    traceability: float = 0.0
    change_impact: float = 0.0
    confidence: float = 1.0
    # Sub-components for auditability
    traceability_provenance: float = 1.0
    traceability_req: float = 0.3
    retrieval_difficulty: float = 0.5

    def as_vector(self) -> list[float]:
        return [
            self.reusability,
            self.cohesion,
            self.stability,
            self.volatility,
            self.traceability,
            self.change_impact,
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AllocationDecision:
    """Final memory allocation record for a KnowledgeUnit under a policy."""

    unit_id: str
    cluster_id: str
    default_allocation: MemoryConfig
    allocation: MemoryConfig
    eligible: bool
    suitability: float
    net_benefit: float
    is_exception: bool
    exception_reason: str = ""
    rationale: str = ""
    policy_name: str = "kam3_rag"
    scores: FactorScores = field(default_factory=FactorScores)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegistryEntry:
    """Versioned allocation registry entry."""

    unit_id: str
    cluster_id: str
    default_allocation: MemoryConfig
    allocation: MemoryConfig
    is_exception: bool
    eligible: bool
    source_version: int
    adapter_version: str
    policy_version: str
    scores_json: str
    rationale: str
    validation_status: str
    status: ActivationStatus
    updated_at: float
    meta_json: str = "{}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryTelemetry:
    """Per-query routing, evidence, quality, and latency record."""

    qid: str
    dataset: str
    question: str
    gold_answer: str
    predicted_answer: str
    route: MemoryConfig
    routes_matched: list[str]
    retrieved_titles: list[str]
    gold_titles: list[str]
    used_adapter: bool
    used_retrieval: bool
    fallback_triggered: bool
    stale_hit: bool
    in_tokens: int
    out_tokens: int
    retrieval_sec: float
    routing_sec: float
    gen_sec: float
    total_sec: float
    em: float = 0.0
    f1: float = 0.0
    containment: float = 0.0
    evidence_recall: float = 0.0
    evidence_precision: float = 0.0
    sf_coverage: float = 0.0
    # Optional update evaluation fields
    is_updated_query: bool = False
    old_answer: str = ""
    is_stale_answer: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
