from __future__ import annotations

import re
from typing import Any, Literal, Optional, get_args, get_origin

from pydantic import BaseModel

from .models import CitationSource, CodeArtifact, DocumentChunk, HistoryMessage

AdapterType = Literal["citation", "document", "history", "code"]


def _is_list_of_model(pytype: Any, model: type[BaseModel]) -> bool:
    try:
        origin = get_origin(pytype)
        if origin not in (list, list | None):  # second path is mostly redundant
            return False
        args = get_args(pytype)
        return bool(args) and isinstance(args[0], type) and issubclass(args[0], model)
    except Exception:
        return False


def get_field_adapter_type(
    field_spec: dict[str, Any], field_name: str | None = None
) -> Optional[AdapterType]:
    """Detect adapter type from field spec (type or metadata or name)."""
    # Metadata hint
    try:
        finfo = field_spec.get("logillm_info")
        if finfo and finfo.metadata and finfo.metadata.get("logillm_type_hint"):
            hint = str(finfo.metadata.get("logillm_type_hint")).lower().strip()
            if hint in {"citation", "document", "history", "code"}:
                return hint  # type: ignore[return-value]
    except Exception:
        pass

    # Type-based
    try:
        t = field_spec.get("type")
        if isinstance(t, type) and issubclass(t, CitationSource):
            return "citation"
        if isinstance(t, type) and issubclass(t, DocumentChunk):
            return "document"
        if isinstance(t, type) and issubclass(t, HistoryMessage):
            return "history"
        if isinstance(t, type) and issubclass(t, CodeArtifact):
            return "code"
        if _is_list_of_model(t, CitationSource):
            return "citation"
        if _is_list_of_model(t, DocumentChunk):
            return "document"
        if _is_list_of_model(t, HistoryMessage):
            return "history"
    except Exception:
        pass

    # Name-based fallback
    name = (field_name or "").lower()
    if name in {"citations", "sources", "references"}:
        return "citation"
    if name in {"document", "chunks", "sections"}:
        return "document"
    if name in {"history", "messages", "conversation"}:
        return "history"
    if name in {"code", "program", "script"}:
        return "code"

    return None


def type_instruction_snippets(adapter_type: AdapterType) -> list[str]:
    if adapter_type == "citation":
        return [
            "Return citations as an array of objects with: title, url?, author?, snippet?",
            "Do not fabricate sources; include valid URLs when available.",
        ]
    if adapter_type == "document":
        return [
            "Return document as an array of chunks: {heading?, text, tags?}",
            "Preserve logical order and avoid mixing metadata into text.",
        ]
    if adapter_type == "history":
        return [
            "Return conversation as an array of messages: {role: user|assistant|system, content}",
        ]
    if adapter_type == "code":
        return [
            "Return {language?, code, explanation?}; put code as plain text (no extra prose).",
            "If applicable, include a fenced code block in the response content for clarity.",
        ]
    return []


def _coerce_citations(value: Any) -> list[CitationSource]:
    if isinstance(value, list) and all(isinstance(x, CitationSource) for x in value):
        return value  # type: ignore[return-value]
    out: list[CitationSource] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                try:
                    out.append(CitationSource(**item))
                except Exception:
                    # Best effort: map common keys
                    out.append(
                        CitationSource(
                            title=str(item.get("title") or item.get("name") or "Untitled"),
                            url=item.get("url"),
                        )
                    )
            elif isinstance(item, str):
                # Parse patterns like "Title - https://..."
                m = re.search(r"(https?://\S+)", item)
                url = m.group(1) if m else None
                title = item[: m.start()].strip(" -") if m else item
                out.append(CitationSource(title=title, url=url))
    elif isinstance(value, str):
        # Bullet list lines with [Title](URL) or Title - URL
        lines = [l.strip("- ") for l in value.splitlines() if l.strip()]
        for line in lines:
            m_md = re.search(r"\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)]+)\)", line)
            m_url = re.search(r"(?P<title>.+?)\s*-\s*(?P<url>https?://\S+)$", line)
            if m_md:
                out.append(CitationSource(title=m_md.group("title"), url=m_md.group("url")))
            elif m_url:
                out.append(
                    CitationSource(title=m_url.group("title").strip(), url=m_url.group("url"))
                )
            else:
                out.append(CitationSource(title=line))
    return out


def _coerce_document(value: Any) -> list[DocumentChunk]:
    if isinstance(value, list) and all(isinstance(x, DocumentChunk) for x in value):
        return value  # type: ignore[return-value]
    out: list[DocumentChunk] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                try:
                    out.append(DocumentChunk(**item))
                except Exception:
                    text = str(item.get("text") or item.get("content") or "")
                    heading = item.get("heading") or item.get("title")
                    out.append(DocumentChunk(text=text, heading=heading))
            elif isinstance(item, str):
                out.append(DocumentChunk(text=item))
    elif isinstance(value, str):
        # Split on simple headings
        parts = re.split(r"(?:^|\n)(#+\s+.+)$", value, flags=re.MULTILINE)
        if len(parts) <= 1:
            out.append(DocumentChunk(text=value))
        else:
            # parts alternates between text and heading groups
            buf_text = []
            current_heading: str | None = None
            for p in parts:
                if not p:
                    continue
                if re.match(r"^#+\s+", p):
                    if buf_text:
                        out.append(
                            DocumentChunk(text="\n".join(buf_text).strip(), heading=current_heading)
                        )
                        buf_text = []
                    current_heading = re.sub(r"^#+\s+", "", p).strip()
                else:
                    buf_text.append(p)
            if buf_text:
                out.append(DocumentChunk(text="\n".join(buf_text).strip(), heading=current_heading))
    return out


def _coerce_history(value: Any) -> list[HistoryMessage]:
    if isinstance(value, list) and all(isinstance(x, HistoryMessage) for x in value):
        return value  # type: ignore[return-value]
    out: list[HistoryMessage] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                try:
                    out.append(HistoryMessage(**item))
                except Exception:
                    role = str(item.get("role") or "assistant")
                    content = str(item.get("content") or item.get("text") or "")
                    out.append(HistoryMessage(role=role, content=content))
            elif isinstance(item, str):
                out.append(HistoryMessage(role="assistant", content=item))
    elif isinstance(value, str):
        for line in value.splitlines():
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(User|Assistant|System):\s*(.+)$", line, flags=re.IGNORECASE)
            if m:
                role = m.group(1).lower()
                content = m.group(2)
                out.append(HistoryMessage(role=role, content=content))
            else:
                out.append(HistoryMessage(role="assistant", content=line))
    return out


def _extract_code_block(text: str) -> tuple[Optional[str], Optional[str]]:
    # ```lang\n ... \n```
    m = re.search(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```", text)
    if m:
        lang = m.group(1) or None
        code = m.group(2).strip("\n")
        return lang, code
    return None, None


def _coerce_code(value: Any) -> CodeArtifact:
    if isinstance(value, CodeArtifact):
        return value
    if isinstance(value, dict):
        try:
            return CodeArtifact(**value)
        except Exception:
            lang = value.get("language")
            code = value.get("code") or value.get("snippet") or ""
            expl = value.get("explanation") or value.get("notes")
            return CodeArtifact(language=lang, code=str(code), explanation=expl)
    if isinstance(value, str):
        lang, code = _extract_code_block(value)
        if code:
            return CodeArtifact(language=lang, code=code)
        # Fallback: take full text as code if it looks like code (has semicolons/braces or def/class)
        if re.search(r"[;{}]|\bdef\b|\bclass\b", value):
            return CodeArtifact(language=None, code=value)
        return CodeArtifact(language=None, code=value)
    # Unknown — stringify
    return CodeArtifact(language=None, code=str(value))


def coerce_typed_output(adapter_type: AdapterType, value: Any) -> Any:
    if adapter_type == "citation":
        return _coerce_citations(value)
    if adapter_type == "document":
        return _coerce_document(value)
    if adapter_type == "history":
        return _coerce_history(value)
    if adapter_type == "code":
        return _coerce_code(value)
    return value


__all__ = [
    "AdapterType",
    "get_field_adapter_type",
    "coerce_typed_output",
    "type_instruction_snippets",
]
