"""Request and response models of the HTTP adapter (wire contract for Platform BE and Swagger)."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

ApiStatus = Literal["running", "paused", "awaiting_review", "completed", "failed"]

# -- engine runs (Platform BE) ------------------------------------------------

ModelRole = Literal["theorist", "methodologist", "skeptic", "judge"]


class LlmSettingsBody(BaseModel):
    """The person's own OpenAI-compatible endpoint for one run; the key is kept in memory only."""

    base_url: str = Field(min_length=8, max_length=500)
    api_key: SecretStr = Field(description="Never stored, logged or returned")
    model: str = Field(min_length=1, max_length=200)
    role_models: dict[ModelRole, str] = Field(
        default_factory=dict, description="Model per agent; unset agents use `model`"
    )


_CORPUS_ID = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
MAX_CORPORA = 10


class RunSourcesBody(BaseModel):
    """Lab sources for one run, reached through the Cloudflare Worker (``api.worker_url``)."""

    corpus_id: str | None = Field(
        default=None,
        pattern=_CORPUS_ID,
        description="PaperLab corpus read in full text and added as anchor papers",
    )
    corpus_ids: list[Annotated[str, Field(pattern=_CORPUS_ID)]] = Field(
        default_factory=list,
        max_length=MAX_CORPORA,
        description=(
            "More PaperLab corpora read in full text and added as anchor papers, next to "
            "`corpus_id`"
        ),
    )
    lab_kg: bool = Field(default=False, description="Search the lab knowledge graph")
    sciatlas: bool = Field(default=False, description="Ids from SciAtlas, records from OpenAlex")
    fulltext: bool = Field(
        default=False,
        description=(
            "Read PDFs Paper Fetch Hub stored (GROBID) in stage 6; on whenever a corpus is picked"
        ),
    )

    @property
    def corpora(self) -> tuple[str, ...]:
        """Every corpus picked, `corpus_id` first, each once (ids compared case-insensitively)."""
        ids = [self.corpus_id, *self.corpus_ids] if self.corpus_id else self.corpus_ids
        return tuple(dict.fromkeys(i.lower() for i in ids))


IntentKind = Literal["test", "compare", "explain", "explore_dataset"]


class CaseIntent(BaseModel):
    kind: IntentKind
    text: str = Field(min_length=12, max_length=500)

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        text = value.strip()
        if not 12 <= len(text) <= 500:
            raise ValueError("Intent text must be 12-500 characters")
        return text


class CaseReference(BaseModel):
    """A citation the researcher gave; plain text, never a literature record."""

    citation: str = Field(min_length=3, max_length=500)

    @field_validator("citation")
    @classmethod
    def clean_citation(cls, value: str) -> str:
        text = value.strip()
        if not 3 <= len(text) <= 500:
            raise ValueError("Citation must be 3-500 characters")
        return text


class RunCase(BaseModel):
    """What the researcher said about the run beyond its topic (optional; holds no secrets)."""

    intent: CaseIntent
    context: str = Field(default="", max_length=4000)
    constraints: list[Annotated[str, Field(max_length=500)]] = Field(
        default_factory=list, max_length=20
    )
    references: list[CaseReference] = Field(default_factory=list, max_length=30)

    @field_validator("context")
    @classmethod
    def clean_context(cls, value: str) -> str:
        return value.strip()

    @field_validator("constraints")
    @classmethod
    def clean_constraints(cls, value: list[str]) -> list[str]:
        return [c.strip() for c in value if c.strip()]


class RunCreateRequest(BaseModel):
    platform_run_id: str = Field(
        min_length=1, max_length=128, description="Run id from Platform BE (idempotency key)"
    )
    topic: str = Field(min_length=12, max_length=1000, description="Research topic")
    domains: list[str] = Field(default_factory=list, max_length=6, description="Academic domains")
    review_mode: Literal["auto", "light", "copilot", "full"] = Field(
        default="copilot", description="Review mode controlling human gates"
    )
    budget_usd: Decimal = Field(default=Decimal("5.00"), gt=0, description="Budget in USD")
    callback_url: str = Field(description="Webhook base URL for event delivery")
    llm: LlmSettingsBody | None = Field(
        default=None, description="Run-scoped model settings; default: the configured model"
    )
    sources: RunSourcesBody | None = Field(default=None, description="Lab sources for this run")
    case: RunCase | None = Field(
        default=None, description="Intent, context, constraints and references given by the user"
    )

    @field_validator("topic")
    @classmethod
    def clean_topic(cls, value: str) -> str:
        text = value.strip()
        if len(text) < 12:
            raise ValueError("Topic must be at least 12 characters")
        return text

    @field_validator("domains")
    @classmethod
    def clean_domains(cls, value: list[str]) -> list[str]:
        return [d.strip() for d in value if d.strip()][:6]


class ExperimentCreateRequest(BaseModel):
    """Stage 2: test one hypothesis of a completed stage-1 run (docs/stage2-experiments.md)."""

    platform_run_id: str = Field(min_length=1, max_length=128, description="New run id")
    callback_url: str = Field(description="Webhook base URL for event delivery")
    parent_run_id: str = Field(min_length=1, max_length=128, description="Stage-1 platform run id")
    parent_engine_run_id: str = Field(default="", max_length=128)
    topic: str = Field(default="", max_length=1000, description="The stage-1 research question")
    hypothesis: dict[str, Any] = Field(description="The stage-8 hypothesis object, unchanged")
    llm: LlmSettingsBody | None = Field(default=None, description="Run-scoped model settings")

    @field_validator("hypothesis")
    @classmethod
    def check_hypothesis(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key in ("id", "statement", "prediction"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                raise ValueError(f"hypothesis.{key} is required")
        if value["prediction"].strip().replace("!=", "≠") not in ("> 0", "< 0", "≠ 0"):
            raise ValueError("hypothesis.prediction must be > 0, < 0 or ≠ 0")
        return value


class ExternalResultsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platform_run_id: str = Field(min_length=1, max_length=128)
    callback_url: str
    parent_run_id: str = Field(min_length=1, max_length=128)
    parent_engine_run_id: str = Field(min_length=1, max_length=128)
    hypothesis: Any = None
    upload: Any = None
    erp_json: str | None = None
    files: Any = Field(default_factory=dict)
    inline_events: bool = False


class ExternalResultRun(BaseModel):
    run_id: str
    popper_run_id: str
    analysis_id: str
    hypothesis_id: str
    verdict: str
    topic: str
    events: list[dict[str, Any]]


class ExternalResultsResponse(BaseModel):
    erp_id: str
    runs: list[ExternalResultRun]


class RunCreateResponse(BaseModel):
    popper_run_id: str
    status: ApiStatus
    cost_usd: str | None = Field(default=None, description="Decimal string; null when unpriced")
    message: str | None = None


class RunStateResponse(BaseModel):
    popper_run_id: str
    status: ApiStatus
    cost_usd: str | None = Field(default=None, description="Decimal string; null when unpriced")
    message: str | None = None
    last_source_seq: int


class GateAnswerRequest(BaseModel):
    option_id: str
    dropped: list[str] = Field(default_factory=list)
    note: str | None = None
    llm: LlmSettingsBody | None = Field(
        default=None, description="Needed when the engine restarted since the run's last start"
    )


class ResumeRequest(BaseModel):
    llm: LlmSettingsBody | None = Field(
        default=None, description="Needed when the engine restarted since the run's last start"
    )


class EventItem(BaseModel):
    source_seq: int
    type: str
    stage_key: str | None = None
    actor: str | None = None
    payload: dict[str, Any]


class EventsBatchResponse(BaseModel):
    events: list[EventItem]


class OkResponse(BaseModel):
    status: str = "ok"
    message: str = ""


# -- stage routes (Swagger / review) -----------------------------------------


class Phase1StartRequest(BaseModel):
    topic: str = Field(description="Research topic")
    domains: list[str] = Field(default_factory=list)
    llm_provider: str | None = Field(
        default=None, description="'bedrock' or 'openai' (default: configured provider)"
    )
    model: str | None = Field(default=None, description="Model id override")
    quality_threshold: float = Field(default=4.0, description="Accepted for compatibility; unused")
    auto_approve: bool = Field(
        default=True, description="true = review mode 'auto', false = 'copilot' (screen gate)"
    )


class Stage1RunRequest(BaseModel):
    topic: str = Field(description="Research topic")
    run_id: str | None = Field(default=None, description="Optional run id; generated otherwise")
    llm_provider: str | None = Field(default=None)
    model: str | None = Field(default=None)


class TextContentUpdate(BaseModel):
    content: str = Field(description="New artifact content (JSON text for JSON artifacts)")
