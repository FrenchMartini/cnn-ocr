from __future__ import annotations

from typing import List

from ocr.layout import Block
from ocr.tables import DetectedTable


def blocks_and_tables_to_markdown(blocks: List[Block], tables: List[DetectedTable]) -> str:
    """
    Convert document layout blocks and tables into a simple Markdown representation.

    Heuristics:
    - First block is rendered as a level-2 heading if it is short.
    - Subsequent blocks are paragraphs.
    - Each detected table is rendered as a Markdown table, using the first row as header
      when possible.
    """
    md_lines: List[str] = []

    # Blocks -> headings / paragraphs
    for i, block in enumerate(blocks):
        block_text_lines: List[str] = []
        for line in block.lines:
            words_sorted = sorted(line.words, key=lambda w: w.bbox[0])
            line_text = " ".join(w.text for w in words_sorted if w.text)
            if line_text.strip():
                block_text_lines.append(line_text.strip())
        if not block_text_lines:
            continue
        block_text = " ".join(block_text_lines)
        if i == 0 and len(block_text) <= 80:
            md_lines.append(f"## {block_text}")
        else:
            md_lines.append("")
            md_lines.append(block_text)

    # Tables -> Markdown tables appended after corresponding blocks
    for tbl in tables:
        # organize cells by (row, col)
        cell_map = {}
        for c in tbl.cells:
            cell_map.setdefault(c.row, {})[c.col] = c.text
        rows_idx = sorted(cell_map.keys())
        if not rows_idx:
            continue
        cols_idx = sorted({col for row in cell_map.values() for col in row.keys()})

        md_lines.append("")
        # Header: first row if available
        header_row = [cell_map[rows_idx[0]].get(c, "") for c in cols_idx]
        if any(s.strip() for s in header_row):
            header = "| " + " | ".join(header_row) + " |"
            sep = "| " + " | ".join("---" for _ in cols_idx) + " |"
            md_lines.append(header)
            md_lines.append(sep)
            data_rows = rows_idx[1:]
        else:
            # No clear header, use generic columns
            header = "| " + " | ".join(f"Col {i+1}" for i in range(len(cols_idx))) + " |"
            sep = "| " + " | ".join("---" for _ in cols_idx) + " |"
            md_lines.append(header)
            md_lines.append(sep)
            data_rows = rows_idx

        for r in data_rows:
            row_vals = [cell_map[r].get(c, "") for c in cols_idx]
            md_lines.append("| " + " | ".join(row_vals) + " |")

    return "\n".join(md_lines).strip() + "\n"


__all__ = ["blocks_and_tables_to_markdown"]

