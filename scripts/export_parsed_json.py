from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, DEFAULT_PARSED_JSON
from src.loaders.pdf_parser_pymupdf import parse_pdf_directory, save_parsed_pages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse PDF files into page-level JSON records.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory that contains PDF files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PARSED_JSON,
        help="Destination JSON file path.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    parsed_pages = parse_pdf_directory(args.input_dir)
    output_file = save_parsed_pages(parsed_pages, args.output)
    print(f"Parsed {len(parsed_pages)} pages into: {output_file}")


if __name__ == "__main__":
    main()
