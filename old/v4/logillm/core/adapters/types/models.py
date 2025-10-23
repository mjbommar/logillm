from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class CitationSource(BaseModel):
    title: str = Field(description="Source title")
    url: Optional[str] = Field(default=None, description="Source URL")
    author: Optional[str] = Field(default=None, description="Author or organization")
    snippet: Optional[str] = Field(default=None, description="Relevant excerpt")


class DocumentChunk(BaseModel):
    heading: Optional[str] = Field(default=None, description="Optional section heading")
    text: str = Field(description="Chunk text content")
    tags: list[str] | None = Field(default=None, description="Optional tags for the chunk")


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant", "system"] = Field(description="Message role")
    content: str = Field(description="Message content")

    @field_validator("role")
    @classmethod
    def _normalize_role(cls, v: str) -> str:
        v2 = v.lower().strip()
        if v2 not in {"user", "assistant", "system"}:
            # Map common aliases
            aliases = {"assistant": {"bot", "ai"}, "user": {"human"}, "system": {"sys"}}
            for target, al in aliases.items():
                if v2 in al:
                    return target
            return "assistant"
        return v2


class CodeArtifact(BaseModel):
    language: Optional[str] = Field(default=None, description="Programming language")
    code: str = Field(description="Code content without surrounding prose")
    explanation: Optional[str] = Field(default=None, description="Optional explanation or notes")


class ImageInput(BaseModel):
    """Image input for multimodal prompts.

    Provide either a URL or raw bytes with an optional media_type.
    """

    url: Optional[str] = Field(default=None, description="Publicly accessible image URL")
    data: Optional[bytes] = Field(
        default=None, description="Raw image bytes if providing local file content"
    )
    media_type: Optional[str] = Field(default=None, description="MIME type, e.g., image/png")
    alt: Optional[str] = Field(default=None, description="Optional alt text or description")

    @field_validator("url")
    @classmethod
    def _normalize_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        vs = v.strip()
        if not vs:
            return None
        return vs


class AudioInput(BaseModel):
    """Audio input for multimodal prompts.

    Provide either a URL or raw bytes with an optional media_type.
    """

    url: Optional[str] = Field(default=None, description="Public URL to audio file")
    data: Optional[bytes] = Field(default=None, description="Raw audio bytes")
    media_type: Optional[str] = Field(default=None, description="MIME type, e.g., audio/mpeg")
    transcript: Optional[str] = Field(default=None, description="Optional transcript if available")

    @field_validator("url")
    @classmethod
    def _normalize_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        vs = v.strip()
        if not vs:
            return None
        return vs


__all__ = [
    "CitationSource",
    "DocumentChunk",
    "HistoryMessage",
    "CodeArtifact",
    "ImageInput",
    "AudioInput",
]
