"""Full text of shortlisted papers, from two lab sources.

* A paper model PaperLab published (``GET /v1/papers/sha256-<hex>/model``, schema
  ``paper-model-v1``) for a paper of the run's PaperLab corpora: its sections and body blocks.
* The PDF Paper Fetch Hub stored, read by GROBID: the Worker looks the DOI up in the lab's R2
  bucket (``papers/{doiKey}.pdf``) and returns GROBID's TEI.

Either one missing is ``None``: stage 6 then reads the abstract, and lists a DOI the lab has no PDF
for so it can be queued in Paper Fetch Hub.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Protocol

from idea2hypothesis.literature.lab import LabGateway
from idea2hypothesis.literature.providers.http import ProviderError

TEI = "{http://www.tei-c.org/ns/1.0}"
#: Characters of body text sent to the model per paper, allocated by section role.
MAX_CHARS = 24000

_ROLE_PRIORITY = {"": 1, "introduction": 2, "background": 3, "appendix": 4}
_ROLE_KEYWORDS = {
    "appendix": r"appendix|appendices|supplementary",
    "results": r"results?|findings?",
    "limitations": r"limitations?|threats? to validity",
    "discussion": r"discussion|analysis",
    "conclusion": r"conclusions?|future work|summary",
    "background": r"background|related work|literature review|preliminaries",
    "introduction": r"introduction",
    "experiments": r"experiment(?:s|al)?|evaluations?|set ?up|datasets?",
    "method": r"methods?|methodolog(?:y|ies)|approach(?:es)?|models?|design|framework|architecture",
}
_ROLE_ALIASES = {
    "related_work": "background",
    "methods": "method",
    "methodology": "method",
    "approach": "method",
    "experiment": "experiments",
    "evaluation": "experiments",
    "experimental_setup": "experiments",
    "result": "results",
    "findings": "results",
    "limitation": "limitations",
    "conclusions": "conclusion",
    "future_work": "conclusion",
    "supplementary": "appendix",
}


def infer_role(heading: str) -> str:
    """Infer a section role from its heading, or return an empty string."""
    heading = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", heading.lower())
    heading = re.sub(r"[-_\s]+", " ", heading)
    for role, keywords in _ROLE_KEYWORDS.items():
        if re.search(rf"\b(?:{keywords})\b", heading):
            return role
    return ""


@dataclass(frozen=True)
class Section:
    heading: str
    text: str
    role: str = ""


@dataclass(frozen=True)
class FullText:
    abstract: str = ""
    sections: tuple[Section, ...] = field(default_factory=tuple)

    def excerpt(self, limit: int = MAX_CHARS) -> list[dict[str, str]]:
        """Budget by role, cut the last selection if needed, and return in reading order."""
        by_priority = sorted(
            enumerate(self.sections), key=lambda item: _ROLE_PRIORITY.get(item[1].role, 0)
        )
        out: dict[int, dict[str, str]] = {}
        left = limit
        for index, section in by_priority:
            if left <= 0:
                break
            text = section.text[:left]
            if not text:
                continue
            out[index] = {"heading": section.heading, "text": text}
            if section.role:
                out[index]["role"] = section.role
            left -= len(text)
        return [out[index] for index in sorted(out)]


class FulltextPort(Protocol):
    async def fetch(self, doi: str) -> FullText | None: ...

    async def fetch_model(self, sha256: str) -> FullText | None: ...


#: Paper model sections and blocks that are not the paper's argument.
_SKIP_ROLES = frozenset({"title", "references"})
_SKIP_BLOCKS = frozenset({"reference", "heading_like", "footnote"})


def published_model_id(sha256: str) -> str:
    """``sha256-<hex>``, the id PaperLab publishes a file's model under ('' if not a SHA-256)."""
    match = re.fullmatch(r"(?:sha256[:-])?([0-9a-f]{64})", sha256.strip().lower())
    return f"sha256-{match.group(1)}" if match else ""


def parse_paper_model(model: Any) -> FullText:
    """Abstract and sections of a PaperLab paper model (``paper-model-v1``) in reading order.

    Raises ``ValueError`` for anything but ``paperlab-paper-model`` version 1.
    """
    if not isinstance(model, dict) or model.get("format") != "paperlab-paper-model":
        raise ValueError("not a PaperLab paper model")
    if model.get("schemaVersion") != 1:
        raise ValueError(f"unsupported paper model version {model.get('schemaVersion')!r}")
    document = model.get("document") if isinstance(model.get("document"), dict) else {}
    metadata = document.get("metadata") if isinstance(document.get("metadata"), dict) else {}
    texts: dict[str, list[str]] = {}
    for block in document.get("blocks") or []:
        if not isinstance(block, dict) or block.get("kind") in _SKIP_BLOCKS:
            continue
        text = re.sub(r"\s+", " ", str(block.get("text") or "")).strip()
        if text:
            texts.setdefault(str(block.get("sectionId")), []).append(text)
    abstract = str(metadata.get("abstract") or "").strip()
    sections: list[Section] = []
    for section in document.get("sections") or []:
        if not isinstance(section, dict):
            continue
        role = re.sub(r"[\s-]+", "_", str(section.get("role") or "").strip().lower())
        if role in _SKIP_ROLES:
            continue
        body = "\n".join(texts.get(str(section.get("id")), []))
        if not body:
            continue
        if role == "abstract":
            abstract = abstract or body
            continue
        heading = str(section.get("title") or "")
        role = _ROLE_ALIASES.get(role, role)
        if role not in _ROLE_KEYWORDS:
            role = infer_role(heading)
        sections.append(Section(heading=heading, text=body, role=role))
    return FullText(abstract=abstract, sections=tuple(sections))


def _text(element: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(element.itertext())).strip()


def parse_tei(xml: str) -> FullText:
    """Abstract and body sections (``<div>`` with ``<head>`` and ``<p>``) of a GROBID TEI file."""
    root = ET.fromstring(xml)
    abstract = " ".join(_text(p) for p in root.iter(f"{TEI}abstract"))
    sections: list[Section] = []
    for body in root.iter(f"{TEI}body"):
        for div in body.iter(f"{TEI}div"):
            head = div.find(f"{TEI}head")
            paragraphs = [_text(p) for p in div.findall(f"{TEI}p")]
            text = "\n".join(p for p in paragraphs if p)
            if text:
                heading = _text(head) if head is not None else ""
                sections.append(Section(heading=heading, text=text, role=infer_role(heading)))
    return FullText(abstract=abstract, sections=tuple(sections))


class GatewayFulltext:
    def __init__(self, gateway: LabGateway) -> None:
        self._gateway = gateway

    async def fetch(self, doi: str) -> FullText | None:
        xml = await self._gateway.post_text("/fulltext", {"doi": doi})
        if not xml:
            return None
        try:
            text = parse_tei(xml)
        except ET.ParseError:
            return None
        return text if text.sections else None

    async def fetch_model(self, sha256: str) -> FullText | None:
        """Sections of the paper model PaperLab published for this file; ``None`` if none."""
        model_id = published_model_id(sha256)
        if not model_id:
            return None
        model = await self._gateway.get_json(f"/v1/papers/{model_id}/model")
        if model is None:
            return None
        try:
            text = parse_paper_model(model)
        except ValueError as exc:
            raise ProviderError(f"paper model {model_id}: {exc}") from exc
        return text if text.sections else None
