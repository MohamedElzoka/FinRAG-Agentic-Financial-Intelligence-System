"""Table-aware chunking for financial filings.

SEC filings arrive as HTML, and when that HTML is flattened to text every
table row ends up on one line: the label first, then the numbers. A plain
character splitter cuts through those lines, so a number gets separated from
the label that says what it is, and the chunk that carries "Total assets"
never comes back for a question about total assets.

This module keeps statement tables together. A block of consecutive table
rows is chunked by rows, every chunk repeats the table's caption and column
header, and no row is ever split from its label. Prose is chunked with the
same recursive splitter as before, so only tables change behaviour.
"""

import re
from typing import Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

# A financial figure: 404,548 / $36,305 / (14,264) / 48.8% / 1,234.5
FIGURE_RE = re.compile(
    r"(?<![\w.])(?:\(\s*)?\$?\s?\d[\d,]*(?:\.\d+)?\s?%?(?:\s*\))?(?![\w])"
)
WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _is_figure_line(line: str) -> bool:
    """True when a line carries numbers, the way a table row does."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.endswith(":"):
        return True
    return bool(FIGURE_RE.search(stripped))


def _is_heading(line: str) -> bool:
    """Short line with no sentence-ending period: a caption, not prose."""
    stripped = line.strip()
    if not stripped or len(stripped) > 140:
        return False
    if stripped.endswith("."):
        return False
    return len(stripped.split()) <= 18


def _find_caption(lines: List[str], block_start: int, max_look_back: int = 3) -> List[str]:
    """Collect the caption lines sitting just above a table block."""
    caption: List[str] = []
    index = block_start - 1
    while index >= 0 and len(caption) < max_look_back:
        line = lines[index].strip()
        if line:
            if not _is_heading(line):
                break
            caption.insert(0, line)
        index -= 1
    return caption


def _table_blocks(lines: List[str], min_rows: int) -> List[tuple]:
    """Find runs of consecutive figure lines that look like a statement table."""
    blocks = []
    start = None
    for index, line in enumerate(lines):
        if _is_figure_line(line):
            if start is None:
                start = index
        else:
            if start is not None:
                blocks.append((start, index))
                start = None
    if start is not None:
        blocks.append((start, len(lines)))

    kept = []
    for start, end in blocks:
        rows = [lines[i] for i in range(start, end)]
        figure_rows = [r for r in rows if FIGURE_RE.search(r)]
        if len(rows) >= min_rows and len(figure_rows) >= 2:
            kept.append((start, end))
    return kept


def _split_rows(
    rows: List[str], caption: List[str], budget: int, max_whole: int = 0
) -> List[Dict[str, object]]:
    """Group table rows into chunks that fit the budget, header repeated.

    A statement table that fits inside max_whole characters stays in one
    chunk: a balance sheet or a cash-flow statement is one statement, and
    splitting it in half is what puts a total in a different chunk from the
    line it totals. Longer tables are grouped by row with the header repeated.
    """
    caption_text = "\n".join(caption)
    whole_length = len(caption_text) + sum(len(row) + 1 for row in rows)
    if max_whole and whole_length <= max_whole:
        body = "\n".join(rows)
        text = f"{caption_text}\n{body}" if caption_text else body
        return [{"text": text, "row_start": 0, "row_end": len(rows)}]
    column_header = [row for row in rows[:2]] if len(rows) > 2 else []
    header_text = "\n".join(caption + column_header)
    groups: List[Dict[str, object]] = []
    current: List[str] = []
    current_len = len(header_text)

    for offset, row in enumerate(rows):
        row_len = len(row) + 1
        if current and current_len + row_len > budget:
            groups.append({"rows": current, "start": offset - len(current), "end": offset})
            current = []
            current_len = len(header_text)
        current.append(row)
        current_len += row_len

    if current:
        groups.append(
            {"rows": current, "start": len(rows) - len(current), "end": len(rows)}
        )

    chunks = []
    for group in groups:
        body = "\n".join(group["rows"])
        # The first group already starts with the column header rows, so only
        # the caption is added there; later groups repeat both.
        prefix = header_text if group["start"] > 0 else caption_text
        text = f"{prefix}\n{body}" if prefix else body
        chunks.append(
            {
                "text": text,
                "row_start": group["start"],
                "row_end": group["end"],
            }
        )
    return chunks


def chunk_document(text: str, config: Dict) -> List[Dict[str, object]]:
    """Chunk a document into prose chunks and whole-row table chunks."""
    chunking = config["chunking"]
    chunk_size = chunking.get("chunk_size", 512)
    overlap = chunking.get("chunk_overlap", 64)
    separators = chunking.get("separators", ["\n\n", "\n", ". ", " "])
    table_budget = chunking.get("table_chunk_chars", 1200)
    table_max_whole = chunking.get("table_max_chars", 2600)
    min_rows = chunking.get("table_min_rows", 3)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=separators,
    )

    lines = text.split("\n")
    blocks = _table_blocks(lines, min_rows)

    pieces: List[Dict[str, object]] = []
    cursor = 0

    def add_prose(start: int, end: int) -> None:
        segment = "\n".join(lines[start:end]).strip()
        if not segment:
            return
        for piece in splitter.split_text(segment):
            pieces.append({"text": piece, "chunk_type": "prose"})

    for start, end in blocks:
        if start > cursor:
            add_prose(cursor, start)

        caption = _find_caption(lines, start)
        rows = [lines[i] for i in range(start, end)]
        caption_text = " ".join(caption)

        for group in _split_rows(rows, caption, table_budget, table_max_whole):
            pieces.append(
                {
                    "text": group["text"],
                    "chunk_type": "table",
                    "table_caption": caption_text,
                    "row_start": group["row_start"],
                    "row_end": group["row_end"],
                }
            )
        cursor = end

    if cursor < len(lines):
        add_prose(cursor, len(lines))

    for index, piece in enumerate(pieces):
        piece["chunk_index"] = index
        piece["total_chunks"] = len(pieces)
    return pieces
