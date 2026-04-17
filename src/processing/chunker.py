from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


SENTENCE_BREAK_RE = re.compile(r"(?<=[。！？；])")
PARAGRAPH_BREAK_RE = re.compile(r"\n{2,}")
LINE_BREAK_RE = re.compile(r"\n")


@dataclass
class PageRecord:
    source: str
    page: int
    content: str


@dataclass
class ChunkRecord:
    chunk_id: str
    source: str
    page: int
    content: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page": self.page,
            "content": self.content,
        }


def load_parsed_pages(json_path: Path | str) -> List[PageRecord]:
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return [PageRecord(**item) for item in payload]


def build_chunks(
    pages: Iterable[PageRecord],
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[ChunkRecord]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    all_chunks: List[ChunkRecord] = []
    for page_record in pages:
        units = _build_semantic_units(page_record.content)
        page_chunks = _chunk_units(units, chunk_size=chunk_size, overlap=overlap)
        for index, chunk_text in enumerate(page_chunks, start=1):
            all_chunks.append(
                ChunkRecord(
                    chunk_id=f"{page_record.source}-p{page_record.page}-c{index}",
                    source=page_record.source,
                    page=page_record.page,
                    content=chunk_text,
                )
            )
    return all_chunks


def save_chunks(chunks: Iterable[ChunkRecord], output_path: Path | str) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.to_dict() for chunk in chunks]
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return destination


def _build_semantic_units(content: str) -> List[str]:
    paragraphs = [segment.strip() for segment in PARAGRAPH_BREAK_RE.split(content) if segment.strip()]
    units: List[str] = []

    for paragraph in paragraphs:
        normalized_paragraph = LINE_BREAK_RE.sub(" ", paragraph).strip()
        if not normalized_paragraph:
            continue

        sentence_parts = [part.strip() for part in SENTENCE_BREAK_RE.split(normalized_paragraph) if part.strip()]
        if sentence_parts:
            units.extend(sentence_parts)
        else:
            units.append(normalized_paragraph)

    return units


def _chunk_units(units: List[str], chunk_size: int, overlap: int) -> List[str]:
    if not units:
        return []

    chunks: List[str] = []
    current_units: List[str] = []
    current_length = 0

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue

        if len(unit) > chunk_size:
            if current_units:
                chunks.append(_join_units(current_units))
                current_units = []
                current_length = 0

            oversize_segments = _split_long_unit(unit, chunk_size=chunk_size, overlap=overlap)
            chunks.extend(oversize_segments[:-1])
            current_units = [oversize_segments[-1]]
            current_length = len(current_units[0])
            continue

        projected_length = current_length + len(unit) + (1 if current_units else 0)
        if current_units and projected_length > chunk_size:
            chunks.append(_join_units(current_units))
            current_units = _build_overlap_units(current_units, overlap)
            current_length = _joined_length(current_units)

        current_units.append(unit)
        current_length = _joined_length(current_units)

    if current_units:
        chunks.append(_join_units(current_units))

    return chunks


def _split_long_unit(unit: str, chunk_size: int, overlap: int) -> List[str]:
    fragments: List[str] = []
    start = 0

    while start < len(unit):
        end = min(start + chunk_size, len(unit))
        if end < len(unit):
            boundary = _find_split_boundary(unit, start, end)
            if boundary > start:
                end = boundary

        fragment = unit[start:end].strip()
        if fragment:
            fragments.append(fragment)

        if end >= len(unit):
            break

        start = max(end - overlap, start + 1)

    return fragments


def _find_split_boundary(text: str, start: int, end: int) -> int:
    preferred_marks = "。！？；，、 "
    for index in range(end - 1, start, -1):
        if text[index] in preferred_marks:
            return index + 1
    return end


def _build_overlap_units(units: List[str], overlap: int) -> List[str]:
    if overlap == 0 or not units:
        return []

    selected: List[str] = []
    total = 0
    for unit in reversed(units):
        next_total = total + len(unit) + (1 if selected else 0)
        if selected and next_total > overlap:
            break
        selected.append(unit)
        total = next_total
        if total >= overlap:
            break

    return list(reversed(selected))


def _join_units(units: List[str]) -> str:
    return "\n".join(unit.strip() for unit in units if unit.strip())


def _joined_length(units: List[str]) -> int:
    if not units:
        return 0
    return len(_join_units(units))
