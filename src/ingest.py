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


def format_table_as_markdown(table: List[List[Optional[str]]]) -> str:
    cleaned_rows = []
    for row in table:
        cleaned = [
            (cell.replace("\n", " ").strip() if cell else "")
            for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return ""

    header = "| " + " | ".join(cleaned_rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * len(cleaned_rows[0])) + " |"
    body = ["| " + " | ".join(r) + " |" for r in cleaned_rows[1:]]
    return "\n".join([header, separator] + body)


class InsurancePDFParser:
    def __init__(self, file_path: str, doc_id: Optional[str] = None, effective_date: Optional[str] = None):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.file_path}")
        self.sha256_hash = compute_sha256(self.file_path)
        self.doc_id = doc_id or self.file_path.stem
        self.effective_date = effective_date

    def _split_prose_and_lists(self, text: str) -> List[Tuple[str, str]]:
        """Splits page text into (chunk_type, content) blocks preserving clause headers."""
        blocks = []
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

            is_list_item = bool(re.match(r"^(\-|\*|•|\([a-z0-9]+\))\s+", stripped))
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
                # 1. Extract tables separately first
                tables = page.extract_tables() or []
                for t_idx, table in enumerate(tables, start=1):
                    md_table = format_table_as_markdown(table)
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

                # 2. Extract narrative text & lists
                text = page.extract_text() or ""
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