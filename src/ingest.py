import hashlib
import re
from pathlib import Path
from typing import List, Optional, Tuple
import pdfplumber
from src.models import DocumentChunk

CLAUSE_PATTERN = re.compile(
    r"^(?:Section|Clause|Article|Endorsement|Schedule)\s+[\w\.\-]+.*$"
    r"|^\d+(?:\.\d+)+\s+[A-Z].*$",
    re.IGNORECASE,
)


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _normalize_cell(cell: Optional[str]) -> str:
    if not cell:
        return ""
    return re.sub(r"\s+", " ", cell.replace("\n", " ")).strip()


def format_table_as_markdown(table: List[List[Optional[str]]]) -> str:
    cleaned_rows: List[List[str]] = []
    for row in table:
        cleaned = [_normalize_cell(cell) for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded_rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded_rows[1:]]
    return "\n".join([header, separator] + body)


def _point_in_bbox(x: float, y: float, bbox: Tuple[float, float, float, float], pad: float = 1.0) -> bool:
    x0, top, x1, bottom = bbox
    return (x0 - pad) <= x <= (x1 + pad) and (top - pad) <= y <= (bottom + pad)


def _extract_prose_text_outside_tables(page: pdfplumber.page.Page, table_bboxes: List[Tuple[float, float, float, float]]) -> str:
    if not table_bboxes:
        return page.extract_text() or ""

    def keep_obj(obj: dict) -> bool:
        if "x0" not in obj or "top" not in obj:
            return True
        cx = (obj["x0"] + obj.get("x1", obj["x0"])) / 2.0
        cy = (obj["top"] + obj.get("bottom", obj["top"])) / 2.0
        return not any(_point_in_bbox(cx, cy, bbox) for bbox in table_bboxes)

    filtered_page = page.filter(keep_obj)
    return filtered_page.extract_text() or ""


class InsurancePDFParser:
    def __init__(
        self,
        file_path: str,
        doc_id: Optional[str] = None,
        effective_date: Optional[str] = None,
    ):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.file_path}")
        self.sha256_hash = compute_sha256(self.file_path)
        self.doc_id = doc_id or self.file_path.stem
        self.effective_date = effective_date

    def _split_prose_and_lists(self, text: str) -> List[Tuple[str, str, str]]:
        """Splits page text into (clause, chunk_type, content) blocks preserving clause headers."""
        blocks: List[Tuple[str, str, str]] = []
        current_clause = "General"
        buffer: List[str] = []
        current_type = "prose"

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            if CLAUSE_PATTERN.match(stripped):
                if buffer:
                    blocks.append((current_clause, current_type, "\n".join(buffer)))
                    buffer = []
                current_clause = stripped
                current_type = "prose"
                continue

            is_list_item = bool(re.match(r"^(?:[-*•]|\([a-z0-9]+\))\s*", stripped))
            line_type = "list" if is_list_item else "prose"

            if buffer and line_type != current_type:
                blocks.append((current_clause, current_type, "\n".join(buffer)))
                buffer = []

            current_type = line_type
            buffer.append(stripped)

        if buffer:
            blocks.append((current_clause, current_type, "\n".join(buffer)))

        return blocks

    def parse(self) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []

        with pdfplumber.open(self.file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                # 1. Detect tables & bounding boxes first
                found_tables = page.find_tables() or []
                table_bboxes = [t.bbox for t in found_tables]

                for t_idx, table_obj in enumerate(found_tables, start=1):
                    table_rows = table_obj.extract() or []
                    md_table = format_table_as_markdown(table_rows)
                    if md_table:
                        chunks.append(
                            DocumentChunk(
                                chunk_id=f"{self.doc_id}_p{page_idx}_t{t_idx}",
                                doc_id=self.doc_id,
                                source_file=self.file_path.name,
                                sha256_hash=self.sha256_hash,
                                page=page_idx,
                                section_or_clause=f"Table {t_idx} (Page {page_idx})",
                                chunk_type="table",
                                content=md_table,
                                effective_date=self.effective_date,
                            )
                        )

                # 2. Extract narrative text & lists outside table bounding boxes
                text = _extract_prose_text_outside_tables(page, table_bboxes)
                text_blocks = self._split_prose_and_lists(text)
                for b_idx, (clause, b_type, content) in enumerate(text_blocks, start=1):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{self.doc_id}_p{page_idx}_{b_type[0]}{b_idx}",
                            doc_id=self.doc_id,
                            source_file=self.file_path.name,
                            sha256_hash=self.sha256_hash,
                            page=page_idx,
                            section_or_clause=clause,
                            chunk_type=b_type,  # type: ignore
                            content=content,
                            effective_date=self.effective_date,
                        )
                    )

        return chunks