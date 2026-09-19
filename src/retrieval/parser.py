"""Offline document parser for text/markdown and safe byte decoding fallback."""
from __future__ import annotations

import hashlib
import re

from .models import ParsedDocument


class DocumentParser:
    def parse(self, *, world_id: str, document_id: str, version_id: str, filename: str, content: bytes, media_type: str = "text/plain") -> ParsedDocument:
        if not content:
            raise ValueError("document is empty")
        if len(content) > 10 * 1024 * 1024:
            raise ValueError("document exceeds 10 MiB limit")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("document must be UTF-8 text in the lightweight parser") from exc
        text = re.sub(r"\r\n?", "\n", text).strip()
        if not text:
            raise ValueError("document has no textual content")
        return ParsedDocument(
            world_id=world_id, document_id=document_id, version_id=version_id,
            filename=filename, media_type=media_type, text=text,
            checksum=hashlib.sha256(content).hexdigest(),
        )
