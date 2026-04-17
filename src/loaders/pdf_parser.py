from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

try:
    import fitz  # type: ignore
except ImportError:
    fitz = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None


WHITESPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
DIGIT_RE = re.compile(r"\d+")
HEADER_PAGE_RE = re.compile(r".*-\d+-.*")
ROMAN_MARK_RE = re.compile(r"^[IVXLCDM]+$", re.IGNORECASE)


@dataclass
class ParsedPage:
    source: str
    page: int
    content: str

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "page": self.page,
            "content": self.content,
        }


def parse_pdf_directory(input_dir: Path | str) -> List[ParsedPage]:
    input_path = Path(input_dir)
    pdf_files = sorted(input_path.glob("*.pdf"))
    parsed_pages: List[ParsedPage] = []

    for pdf_file in pdf_files:
        parsed_pages.extend(parse_pdf_file(pdf_file))

    return parsed_pages


def parse_pdf_file(pdf_path: Path | str) -> List[ParsedPage]:
    pdf_file = Path(pdf_path)
    raw_pages = _extract_pdf_pages(pdf_file)

    repeated_headers = _find_repeated_edge_lines(raw_pages, edge="head")
    repeated_footers = _find_repeated_edge_lines(raw_pages, edge="tail")

    cleaned_pages: List[ParsedPage] = []
    for page_index, lines in enumerate(raw_pages, start=1):
        cleaned_content = _clean_page_lines(lines, repeated_headers, repeated_footers)
        if not cleaned_content:
            continue

        cleaned_pages.append(
            ParsedPage(
                source=pdf_file.name,
                page=page_index,
                content=cleaned_content,
            )
        )

    return cleaned_pages


def save_parsed_pages(parsed_pages: Iterable[ParsedPage], output_path: Path | str) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = [page.to_dict() for page in parsed_pages]
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return destination


def _extract_pdf_pages(pdf_file: Path) -> List[List[str]]:
    if fitz is not None:
        doc = fitz.open(pdf_file)
        try:
            return [_extract_lines(page.get_text("text")) for page in doc]
        finally:
            doc.close()

    if pdfplumber is not None:
        with pdfplumber.open(str(pdf_file)) as pdf:
            return [_extract_lines(page.extract_text() or "") for page in pdf.pages]

    raise ImportError("No PDF parser available. Please install PyMuPDF or pdfplumber.")


def _extract_lines(text: str) -> List[str]:
    lines = []
    for raw_line in text.splitlines():
        normalized = _normalize_line(raw_line)
        if normalized:
            lines.append(normalized)
    return lines


def _normalize_line(line: str) -> str:
    collapsed = WHITESPACE_RE.sub(" ", line).strip()
    return collapsed


def _find_repeated_edge_lines(pages: List[List[str]], edge: str) -> set[str]:
    candidates: List[str] = []
    signature_map: dict[str, set[str]] = {}
    for lines in pages:
        if not lines:
            continue
        candidate = lines[0] if edge == "head" else lines[-1]
        if _is_repeating_candidate(candidate):
            signature = _line_signature(candidate)
            candidates.append(signature)
            signature_map.setdefault(signature, set()).add(candidate)

    counts = Counter(candidates)
    repeated_signatures = {line for line, count in counts.items() if count >= 2}
    repeated_lines: set[str] = set()
    for signature in repeated_signatures:
        repeated_lines.update(signature_map.get(signature, set()))
    return repeated_lines


def _is_repeating_candidate(line: str) -> bool:
    if len(line) > 60:
        return False
    if len(line) < 2:
        return False
    return True


def _line_signature(line: str) -> str:
    normalized = DIGIT_RE.sub("#", line)
    normalized = normalized.replace("（", "(").replace("）", ")")
    normalized = normalized.replace("—", "-").replace("－", "-")
    return normalized


def _clean_page_lines(lines: List[str], repeated_headers: set[str], repeated_footers: set[str]) -> str:
    working_lines = list(lines)

    while working_lines and (
        working_lines[0] in repeated_headers or _looks_like_header_or_footer(working_lines[0])
    ):
        working_lines = working_lines[1:]

    while working_lines and (
        working_lines[-1] in repeated_footers or _looks_like_header_or_footer(working_lines[-1])
    ):
        working_lines = working_lines[:-1]

    content = "\n".join(working_lines)
    content = MULTI_NEWLINE_RE.sub("\n\n", content).strip()
    return content


def _looks_like_header_or_footer(line: str) -> bool:
    if len(line) <= 3 and ROMAN_MARK_RE.match(line):
        return True
    if HEADER_PAGE_RE.match(line) and len(line) <= 40:
        return True
    if line.isdigit() and len(line) <= 4:
        return True
    return False
