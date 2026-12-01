"""PaperLab corpora of a run, read as anchor papers.

PaperLab is a full-text reading tool, not a discovery engine: the corpora a person picks are a
seed set that joins the candidates of stage 4 (they are not search results), skips the keyword
pre-filter and the shortlist cap of stage 5, and is read in full text in stage 6 from the paper
models PaperLab published (``sha256-<hex>`` of the file).

A corpus is read from the new store (``/v1/data/corpora/{id}``: the corpus itself, 204 when
missing) and then from the legacy store (``/corpora/{id}``: ``{"corpus": ..., "version"}``, 404).
Members are resolved in OpenAlex by OpenAlex id or DOI; a member that has neither but has a
published model is resolved by the DOI in that model. Every other member is listed as unresolved
with a reason; nothing is invented for it. Errors are recorded, never swallowed.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from idea2hypothesis.literature.fulltext import published_model_id
from idea2hypothesis.literature.lab import LabGateway
from idea2hypothesis.literature.models import Paper, SourceRecord, normalise_doi
from idea2hypothesis.literature.providers.http import ProviderError
from idea2hypothesis.literature.providers.openalex import OpenAlexProvider

#: Provider name of the source record an anchor carries (one per corpus member).
CORPUS_PROVIDER = "paperlab_corpus"
#: Members read from one corpus at most; anchors skip the shortlist cap, so this bounds cost.
MAX_MEMBERS = 200
PAPERLAB_URL = "https://hyperdatalab-paragraph-lab.web.app"


@dataclass(frozen=True)
class CorpusMember:
    corpus_id: str
    member_id: str
    title: str = ""
    dois: tuple[str, ...] = ()
    openalex_ids: tuple[str, ...] = ()
    sha256: tuple[str, ...] = ()
    text_read: str = ""

    @property
    def key(self) -> str:
        """``source_id`` of the anchor's source record: ``{corpus_id}/{member_id}``."""
        return f"{self.corpus_id}/{self.member_id}"


@dataclass
class CorpusSeed:
    """Anchor papers of a run's corpora, members that could not be resolved, and errors."""

    requested: tuple[str, ...] = ()
    anchors: list[Paper] = field(default_factory=list)
    members: dict[str, CorpusMember] = field(default_factory=dict)
    unresolved: list[dict[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def anchor_rows(self, papers: Sequence[Paper]) -> list[dict[str, Any]]:
        """One row per deduplicated paper that came from a corpus (``anchors.jsonl``)."""
        rows: list[dict[str, Any]] = []
        for paper in papers:
            keys = [r.source_id for r in paper.source_records if r.provider == CORPUS_PROVIDER]
            members = [self.members[k] for k in keys if k in self.members]
            if not members:
                continue
            sha = list(dict.fromkeys(s for m in members for s in m.sha256))
            rows.append(
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "doi": paper.doi or None,
                    "corpus_ids": list(dict.fromkeys(m.corpus_id for m in members)),
                    "member_ids": [m.member_id for m in members],
                    "sha256": sha,
                    "text_read": next((m.text_read for m in members if m.text_read), None),
                }
            )
        return rows

    def summary(self, resolved: int) -> dict[str, Any]:
        """The ``anchors`` entry of ``search_meta.json``."""
        return {
            "requested": list(self.requested),
            "members": len(self.members) + len(self.unresolved),
            "resolved": resolved,
            "unresolved": list(self.unresolved),
            "errors": list(self.errors),
        }


class CorpusPort(Protocol):
    corpus_ids: tuple[str, ...]

    async def read(self) -> CorpusSeed: ...


def _short_openalex(value: str) -> str:
    short = value.strip().rsplit("/", 1)[-1].upper()
    return short if re.fullmatch(r"W\d+", short) else ""


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, str) and v.strip()]


def parse_member(corpus_id: str, raw: Any) -> CorpusMember | None:
    """A corpus member (PaperLab ``CorpusMemberSchema``), or ``None`` when it has no id."""
    if not isinstance(raw, dict) or not str(raw.get("memberId") or "").strip():
        return None
    ids = raw.get("identifiers") if isinstance(raw.get("identifiers"), dict) else {}
    dois = [normalise_doi(d) for d in [ids.get("doi") or "", *_strings(ids.get("doiAliases"))]]
    oa = [ids.get("openalexId") or "", *_strings(ids.get("openalexIdAliases"))]
    sha = [s for s in _strings(ids.get("sha256")) if published_model_id(s)]
    return CorpusMember(
        corpus_id=corpus_id,
        member_id=str(raw["memberId"]).strip(),
        title=re.sub(r"\s+", " ", str(raw.get("title") or "")).strip(),
        dois=tuple(dict.fromkeys(d for d in dois if d)),
        openalex_ids=tuple(dict.fromkeys(s for s in map(_short_openalex, oa) if s)),
        sha256=tuple(dict.fromkeys(sha)),
        text_read=str(raw.get("textRead") or ""),
    )


async def _read_corpus(gateway: LabGateway, corpus_id: str, errors: list[str]) -> dict | None:
    """The corpus body from the new store, else the legacy store; errors are recorded."""
    for path in (f"/v1/data/corpora/{corpus_id}", f"/corpora/{corpus_id}"):
        try:
            body = await gateway.get_json(path)
        except ProviderError as exc:
            errors.append(f"corpus {corpus_id}: {exc}")
            continue
        if isinstance(body, dict):
            return body["corpus"] if isinstance(body.get("corpus"), dict) else body
    errors.append(f"corpus {corpus_id}: not found in PaperLab")
    return None


async def _model_doi(gateway: LabGateway, member: CorpusMember, errors: list[str]) -> str:
    """DOI recorded in the member's published paper model ('' when there is none)."""
    for sha in member.sha256:
        model_id = published_model_id(sha)
        try:
            model = await gateway.get_json(f"/v1/papers/{model_id}/model")
        except ProviderError as exc:
            errors.append(f"member {member.key}: {exc}")
            continue
        metadata = ((model or {}).get("document") or {}).get("metadata") or {}
        doi = normalise_doi(str(metadata.get("doi") or ""))
        if doi:
            return doi
    return ""


def _anchor(paper: Paper, member: CorpusMember) -> Paper:
    record = SourceRecord(provider=CORPUS_PROVIDER, source_id=member.key, url=PAPERLAB_URL)
    return dataclasses.replace(paper, source_records=(*paper.source_records, record))


async def read_corpora(
    gateway: LabGateway,
    corpus_ids: Sequence[str],
    openalex: OpenAlexProvider,
    *,
    max_members: int = MAX_MEMBERS,
) -> CorpusSeed:
    """Read every corpus and resolve its members in OpenAlex (one lookup for all of them)."""
    seed = CorpusSeed(requested=tuple(corpus_ids))
    members: list[CorpusMember] = []
    for corpus_id in seed.requested:
        body = await _read_corpus(gateway, corpus_id, seed.errors)
        raw = body.get("members") if isinstance(body, dict) else None
        own = [m for m in (parse_member(corpus_id, r) for r in raw or []) if m is not None]
        if len(own) > max_members:
            seed.errors.append(
                f"corpus {corpus_id}: {len(own)} members; only the first {max_members} were read"
            )
            own = own[:max_members]
        members += own

    for i, member in enumerate(members):
        if not member.dois and not member.openalex_ids and member.sha256:
            doi = await _model_doi(gateway, member, seed.errors)
            if doi:
                members[i] = dataclasses.replace(member, dois=(doi,))

    wanted = [m for m in members if m.dois or m.openalex_ids]
    for member in members:
        if not (member.dois or member.openalex_ids):
            seed.unresolved.append(_unresolved(member, "no DOI or OpenAlex id"))
    found: list[Paper] = []
    if wanted:
        ids = dict.fromkeys(m.openalex_ids[0] for m in wanted if m.openalex_ids)
        dois = dict.fromkeys(m.dois[0] for m in wanted if m.dois)
        try:
            found = await openalex.lookup(openalex_ids=list(ids), dois=list(dois))
        except ProviderError as exc:
            seed.errors.append(f"OpenAlex lookup of corpus members: {exc}")
            seed.unresolved += [_unresolved(m, "OpenAlex lookup failed") for m in wanted]
            return seed
    by_id: dict[str, Paper] = {}
    by_doi: dict[str, Paper] = {}
    for paper in found:
        for record in paper.source_records:
            if short := _short_openalex(record.source_id):
                by_id[short] = paper
        if paper.doi:
            by_doi[normalise_doi(paper.doi)] = paper
    for member in wanted:
        paper = next((by_id[i] for i in member.openalex_ids if i in by_id), None) or next(
            (by_doi[d] for d in member.dois if d in by_doi), None
        )
        if paper is None:
            seed.unresolved.append(_unresolved(member, "not found in OpenAlex"))
            continue
        if not paper.title.strip():
            seed.unresolved.append(_unresolved(member, "OpenAlex record has no title"))
            continue
        seed.members[member.key] = member
        seed.anchors.append(_anchor(paper, member))
    return seed


def _unresolved(member: CorpusMember, reason: str) -> dict[str, str]:
    return {
        "corpus_id": member.corpus_id,
        "member_id": member.member_id,
        "title": member.title,
        "doi": member.dois[0] if member.dois else "",
        "reason": reason,
    }


class GatewayCorpora:
    """:class:`CorpusPort` over the run's Worker gateway; read once, in stage 4."""

    def __init__(
        self, gateway: LabGateway, corpus_ids: Sequence[str], openalex: OpenAlexProvider
    ) -> None:
        self._gateway = gateway
        self.corpus_ids = tuple(corpus_ids)
        self._openalex = openalex

    async def read(self) -> CorpusSeed:
        return await read_corpora(self._gateway, self.corpus_ids, self._openalex)
