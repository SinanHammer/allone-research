"""Core data model (handoff §3).

Every record is immutable (frozen). A change is a new version of the same id,
written through a change proposal in the store; nothing is overwritten.

Fixed core fields are typed; domain-specific detail lives in `conditions`
(free key/value, see `kb.schema.domain`) and `Entity.external_ids`.
"""

from __future__ import annotations

import re
import uuid
from datetime import date, datetime, timezone
from enum import Enum
from typing import Annotated, ClassVar, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# ids


KINDS = (
    "source",
    "assertion",
    "claim",
    "evidence",
    "entity",
    "relation",
    "hypothesis",
    "goal",
)

_ID_BODY = re.compile(r"^[A-Za-z0-9._\-]+$")


def new_id(kind: str) -> str:
    """Random id of the form `<kind>:<16 hex>`."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    return f"{kind}:{uuid.uuid4().hex[:16]}"


def kind_of(record_id: str) -> str:
    """Return the kind prefix of an id, validating its shape."""
    kind, sep, body = record_id.partition(":")
    if not sep or kind not in KINDS or not _ID_BODY.match(body):
        raise ValueError(f"malformed id {record_id!r}")
    return kind


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# shared pieces


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Provenance(_Frozen):
    """Who/what produced this version of a record."""

    actor: str = Field(min_length=1, description="e.g. 'pipeline.extract@0.1', 'model:claude-opus-5-5', 'human:reviewer'")
    method: str = Field(min_length=1, description="what was done, e.g. 'extract', 'check', 'manual_edit'")
    at: datetime = Field(default_factory=_utcnow)
    run_id: Optional[str] = None
    inputs: tuple[str, ...] = ()


class Locator(_Frozen):
    """Position inside a source. At least one structural anchor plus a short verbatim quote."""

    page: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = None
    table: Optional[str] = None
    figure: Optional[str] = None
    paragraph: Optional[int] = Field(default=None, ge=1)
    char_start: Optional[int] = Field(default=None, ge=0)
    char_end: Optional[int] = Field(default=None, ge=0)
    quote: str = Field(min_length=1, max_length=400, description="verbatim span from the source")

    @model_validator(mode="after")
    def _anchor(self) -> "Locator":
        if not any(v is not None for v in (self.page, self.section, self.table, self.figure)):
            raise ValueError("locator needs at least one of page/section/table/figure")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must be given together")
        if self.char_start is not None and self.char_end is not None and self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


ConditionValue = Union[str, int, float, bool]


class Record(_Frozen):
    """Base of all stored objects."""

    KIND: ClassVar[str]
    id: str
    version: int = Field(default=1, ge=1)
    provenance: Provenance

    @field_validator("id")
    @classmethod
    def _id_kind(cls, v: str) -> str:
        if kind_of(v) != cls.KIND:
            raise ValueError(f"id {v!r} must start with '{cls.KIND}:'")
        return v

    def next_version(self, provenance: Provenance, **changes) -> "Record":
        """Return a validated copy with version+1 and the given field changes."""
        data = self.model_dump()
        data.update(changes)
        data["version"] = self.version + 1
        data["provenance"] = provenance
        return type(self).model_validate(data)


def _check_ids(values, kind: str, field: str) -> None:
    for v in values:
        if kind_of(v) != kind:
            raise ValueError(f"{field} must contain {kind} ids, got {v!r}")


# ---------------------------------------------------------------------------
# Source


class SourceKind(str, Enum):
    PAPER = "paper"
    DATASET = "dataset"
    CODE = "code"
    EXPERIMENT_LOG = "experiment_log"


class License(str, Enum):
    CC_BY = "cc-by"
    CC_BY_SA = "cc-by-sa"
    CC0 = "cc0"
    CC_BY_NC = "cc-by-nc"
    CC_BY_NC_SA = "cc-by-nc-sa"
    CC_BY_NC_ND = "cc-by-nc-nd"
    CC_BY_ND = "cc-by-nd"
    ARXIV_NONEXCLUSIVE = "arxiv-nonexclusive"
    PUBLISHER_OA_OTHER = "publisher-oa-other"
    APACHE_2 = "apache-2.0"
    MIT = "mit"
    UNKNOWN = "unknown"


# D-005: only these allow storing parsed full text in the repo.
FULLTEXT_STORABLE = frozenset({License.CC_BY, License.CC_BY_SA, License.CC0, License.APACHE_2, License.MIT})


class RetractionStatus(str, Enum):
    NONE = "none"
    CORRECTED = "corrected"
    EXPRESSION_OF_CONCERN = "expression_of_concern"
    RETRACTED = "retracted"
    WITHDRAWN = "withdrawn"


class Source(Record):
    KIND: ClassVar[str] = "source"
    kind: Literal["source"] = "source"
    source_kind: SourceKind
    title: str = Field(min_length=1)
    authors: tuple[str, ...] = ()
    affiliations: tuple[str, ...] = ()
    published: Optional[date] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    source_version: Optional[str] = Field(default=None, description="e.g. arXiv 'v2'")
    url: Optional[str] = None
    license: License
    retraction: RetractionStatus = RetractionStatus.NONE
    raw_path: Optional[str] = Field(default=None, description="path of raw parse output under data/raw/")
    raw_sha256: Optional[str] = None

    @model_validator(mode="after")
    def _identifier(self) -> "Source":
        if not (self.doi or self.arxiv_id or self.url):
            raise ValueError("source needs at least one of doi/arxiv_id/url")
        return self

    @property
    def fulltext_storable(self) -> bool:
        return self.license in FULLTEXT_STORABLE


# ---------------------------------------------------------------------------
# Assertion


class CheckStatus(str, Enum):
    UNCHECKED = "unchecked"
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class CheckResult(_Frozen):
    status: CheckStatus = CheckStatus.UNCHECKED
    checker: Optional[str] = None
    rationale: Optional[str] = None

    @model_validator(mode="after")
    def _checker_present(self) -> "CheckResult":
        if self.status != CheckStatus.UNCHECKED and not self.checker:
            raise ValueError("a check result other than 'unchecked' needs a checker")
        return self


class Assertion(Record):
    """One concrete statement in one source, always bound to its location."""

    KIND: ClassVar[str] = "assertion"
    kind: Literal["assertion"] = "assertion"
    source_id: str
    locator: Locator
    text: str = Field(min_length=1)
    is_citation: bool = Field(default=False, description="restates another work's result: a citation, not new evidence")
    cited_reference: Optional[str] = None
    check: CheckResult = CheckResult()

    @model_validator(mode="after")
    def _refs(self) -> "Assertion":
        _check_ids([self.source_id], "source", "source_id")
        if self.is_citation and not self.cited_reference:
            raise ValueError("a citation assertion needs cited_reference")
        return self


# ---------------------------------------------------------------------------
# Claim


class Granularity(str, Enum):
    DATA_POINT = "data_point"
    EMPIRICAL_FINDING = "empirical_finding"
    MECHANISM = "mechanism"


class ClaimType(str, Enum):
    QUANTITATIVE_MEASUREMENT = "quantitative_measurement"
    COMPARISON = "comparison"
    QUALITATIVE_FINDING = "qualitative_finding"
    EXPLANATION = "explanation"
    THEORETICAL = "theoretical"


class Origin(str, Enum):
    LITERATURE = "literature"
    AGENT = "agent"
    HUMAN = "human"


class Flag(str, Enum):
    DISPUTED = "disputed"
    SOURCE_RETRACTED = "source_retracted"
    SUPERSEDED = "superseded"
    PENDING_REVIEW = "pending_review"
    UPSTREAM_CHANGED = "upstream_changed"


class ReviewStatus(str, Enum):
    NONE = "none"
    APPROVED = "approved"
    REJECTED = "rejected"


class Quantity(_Frozen):
    property: str = Field(min_length=1)
    value: Union[float, tuple[float, float]]
    unit: str = Field(default="", description="'' for dimensionless, e.g. perplexity")
    comparator: Literal["=", "<", "<=", ">", ">=", "~"] = "="

    @field_validator("value")
    @classmethod
    def _range(cls, v):
        if isinstance(v, tuple) and v[0] > v[1]:
            raise ValueError("range lower bound exceeds upper bound")
        return v


class Verification(_Frozen):
    """Handoff §5. `level` is what the claim's own evidence supports;
    `effective_level` is capped by the claims it depends on (computed by the store)."""

    level: int = Field(default=0, ge=0, le=5)
    effective_level: int = Field(default=0, ge=0, le=5)
    independent_sources: int = Field(default=0, ge=0)
    flags: frozenset[Flag] = frozenset()

    @model_validator(mode="after")
    def _cap(self) -> "Verification":
        if self.effective_level > self.level:
            raise ValueError("effective_level cannot exceed level")
        return self


class Claim(Record):
    """Canonical proposition aggregated from assertions. Merges happen only here and stay reversible."""

    KIND: ClassVar[str] = "claim"
    kind: Literal["claim"] = "claim"
    statement: str = Field(min_length=1)
    claim_type: ClaimType
    granularity: Granularity
    entities: tuple[str, ...] = ()
    quantity: Optional[Quantity] = None
    conditions: dict[str, ConditionValue] = Field(default_factory=dict)
    assertions: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    verification: Verification = Verification()
    origin: Origin = Origin.LITERATURE
    review: ReviewStatus = ReviewStatus.NONE
    merged_into: Optional[str] = Field(default=None, description="set when this claim was merged; cleared on split")

    @model_validator(mode="after")
    def _rules(self) -> "Claim":
        _check_ids(self.entities, "entity", "entities")
        _check_ids(self.assertions, "assertion", "assertions")
        _check_ids(self.evidence, "evidence", "evidence")
        if self.merged_into is not None:
            _check_ids([self.merged_into], "claim", "merged_into")
            if self.merged_into == self.id:
                raise ValueError("a claim cannot be merged into itself")
        if self.claim_type == ClaimType.QUANTITATIVE_MEASUREMENT and self.quantity is None:
            raise ValueError("quantitative_measurement claims need a quantity")
        if self.origin == Origin.LITERATURE and not self.assertions:
            raise ValueError("literature claims need at least one assertion")
        return self

    @property
    def dependable(self) -> bool:
        """Whether other claims may depend on this one (handoff §5, D-008)."""
        if self.merged_into is not None or self.review == ReviewStatus.REJECTED:
            return False
        if self.origin == Origin.AGENT:
            return self.review == ReviewStatus.APPROVED or self.verification.level >= 3
        return True


# ---------------------------------------------------------------------------
# Evidence


class EvidenceKind(str, Enum):
    EXPERIMENT = "experiment"
    BENCHMARK_TABLE = "benchmark_table"
    COMPUTATION = "computation"
    CODE_RUN = "code_run"
    DATASET_ANALYSIS = "dataset_analysis"
    PROOF = "proof"


class ExecutionRecord(_Frozen):
    """Required for code runs (verification-gap survey: seeds, versions, commands, hardware, outputs)."""

    command: str = Field(min_length=1)
    code_ref: str = Field(min_length=1, description="repo URL + commit")
    environment: dict[str, str] = Field(default_factory=dict)
    hardware: str = Field(min_length=1)
    seed: Optional[int] = None
    output_path: Optional[str] = None


class Evidence(Record):
    KIND: ClassVar[str] = "evidence"
    kind: Literal["evidence"] = "evidence"
    source_id: str
    locator: Optional[Locator] = None
    evidence_kind: EvidenceKind
    method: Optional[str] = None
    conditions: dict[str, ConditionValue] = Field(default_factory=dict)
    assertion_id: Optional[str] = None
    execution: Optional[ExecutionRecord] = None

    @model_validator(mode="after")
    def _rules(self) -> "Evidence":
        _check_ids([self.source_id], "source", "source_id")
        if self.assertion_id:
            _check_ids([self.assertion_id], "assertion", "assertion_id")
        if self.evidence_kind == EvidenceKind.CODE_RUN:
            if self.execution is None:
                raise ValueError("code_run evidence needs an execution record")
        elif self.locator is None:
            raise ValueError("evidence other than code_run needs a locator")
        return self


# ---------------------------------------------------------------------------
# Entity


class EntityType(str, Enum):
    MODEL = "model"
    METHOD = "method"
    DATASET = "dataset"
    METRIC = "metric"
    HARDWARE = "hardware"
    SOFTWARE = "software"
    CONCEPT = "concept"


class Entity(Record):
    KIND: ClassVar[str] = "entity"
    kind: Literal["entity"] = "entity"
    entity_type: EntityType
    name: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    external_ids: dict[str, str] = Field(default_factory=dict, description="e.g. {'hf': 'meta-llama/Llama-2-7b-hf'}")
    description: Optional[str] = None


# ---------------------------------------------------------------------------
# Relation


class RelationType(str, Enum):
    SUPPORTS = "supports"
    REFUTES = "refutes"
    DEPENDS_ON = "depends_on"
    CONTRADICTS = "contradicts"
    REFINES = "refines"
    GENERALIZES = "generalizes"
    EQUIVALENT = "equivalent"
    SUPERSEDED_BY = "superseded_by"
    # concept structure for learning paths: subject entity requires understanding object entity
    PREREQUISITE = "prerequisite"


# allowed (subject kinds, object kinds) per relation type
RELATION_ENDPOINTS: dict[RelationType, tuple[frozenset[str], frozenset[str]]] = {
    RelationType.SUPPORTS: (frozenset({"evidence"}), frozenset({"claim", "hypothesis"})),
    RelationType.REFUTES: (frozenset({"evidence"}), frozenset({"claim", "hypothesis"})),
    # claims never depend on hypotheses; hypotheses may depend on claims
    RelationType.DEPENDS_ON: (frozenset({"claim", "hypothesis"}), frozenset({"claim"})),
    RelationType.CONTRADICTS: (frozenset({"claim"}), frozenset({"claim"})),
    RelationType.REFINES: (frozenset({"claim"}), frozenset({"claim"})),
    RelationType.GENERALIZES: (frozenset({"claim"}), frozenset({"claim"})),
    RelationType.EQUIVALENT: (frozenset({"claim"}), frozenset({"claim"})),
    RelationType.SUPERSEDED_BY: (frozenset({"claim"}), frozenset({"claim"})),
    RelationType.PREREQUISITE: (frozenset({"entity"}), frozenset({"entity"})),
}

SYMMETRIC_RELATIONS = frozenset({RelationType.CONTRADICTS, RelationType.EQUIVALENT})


class Relation(Record):
    KIND: ClassVar[str] = "relation"
    kind: Literal["relation"] = "relation"
    relation_type: RelationType
    subject: str
    object: str
    active: bool = Field(default=True, description="retract by writing a new version with active=False")
    note: Optional[str] = None
    cites: tuple[str, ...] = Field(default=(), description="claims that ground this relation (e.g. a prerequisite edge)")

    @model_validator(mode="after")
    def _endpoints(self) -> "Relation":
        _check_ids(self.cites, "claim", "cites")
        if self.relation_type == RelationType.PREREQUISITE and not self.cites:
            raise ValueError("a prerequisite edge must cite the claims that ground it")
        subj_kinds, obj_kinds = RELATION_ENDPOINTS[self.relation_type]
        sk, ok = kind_of(self.subject), kind_of(self.object)
        if sk not in subj_kinds or ok not in obj_kinds:
            raise ValueError(f"{self.relation_type.value} not allowed from {sk} to {ok}")
        if self.subject == self.object:
            raise ValueError("relation endpoints must differ")
        return self


# ---------------------------------------------------------------------------
# Hypothesis and Goal


class HypothesisStatus(str, Enum):
    PROPOSED = "proposed"
    TESTING = "testing"
    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    ABANDONED = "abandoned"


class Hypothesis(Record):
    """Unverified inference. Kept apart from claims; claims cannot depend on it."""

    KIND: ClassVar[str] = "hypothesis"
    kind: Literal["hypothesis"] = "hypothesis"
    statement: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    based_on: tuple[str, ...] = Field(min_length=1, description="claim ids every reasoning step cites")
    goal_id: Optional[str] = None
    status: HypothesisStatus = HypothesisStatus.PROPOSED
    prediction: Optional[str] = None
    success_criteria: Optional[str] = None
    preregistered_at: Optional[datetime] = None
    # novelty check before testing: existing claims / earlier hypotheses (incl. failed ones) found
    novelty_related: tuple[str, ...] = ()
    novelty_note: Optional[str] = None
    # expected information per unit cost, used to rank hypotheses (handoff §6)
    priority: Optional[float] = None
    result_evidence: tuple[str, ...] = Field(default=(), description="evidence ids written back by the test")

    @model_validator(mode="after")
    def _rules(self) -> "Hypothesis":
        _check_ids(self.based_on, "claim", "based_on")
        _check_ids(self.result_evidence, "evidence", "result_evidence")
        for r in self.novelty_related:
            if kind_of(r) not in ("claim", "hypothesis"):
                raise ValueError("novelty_related must reference claims or hypotheses")
        if self.status in (HypothesisStatus.CONFIRMED, HypothesisStatus.REFUTED) and not self.result_evidence:
            raise ValueError("a confirmed/refuted hypothesis must point to its result evidence")
        if self.goal_id:
            _check_ids([self.goal_id], "goal", "goal_id")
        if self.status in (HypothesisStatus.TESTING, HypothesisStatus.CONFIRMED, HypothesisStatus.REFUTED):
            if not (self.prediction and self.success_criteria and self.preregistered_at):
                raise ValueError("testing a hypothesis requires a preregistered prediction and success criteria")
        return self


class Goal(Record):
    KIND: ClassVar[str] = "goal"
    kind: Literal["goal"] = "goal"
    title: str = Field(min_length=1)
    description: str = ""
    priority: int = Field(default=0, description="higher first; set by humans")
    owner: str = Field(min_length=1)
    open: bool = True


AnyRecord = Annotated[
    Union[Source, Assertion, Claim, Evidence, Entity, Relation, Hypothesis, Goal],
    Field(discriminator="kind"),
]

RECORD_TYPES: dict[str, type[Record]] = {
    cls.KIND: cls for cls in (Source, Assertion, Claim, Evidence, Entity, Relation, Hypothesis, Goal)
}
