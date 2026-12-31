from dataclasses import dataclass, asdict
from typing import Literal, Optional, Dict, Any
import json


ChunkType = Literal["prose", "table", "list"]


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    source_file: str
    sha256_hash: str
    page: int
    section_or_clause: str
    chunk_type: ChunkType
    content: str
    effective_date: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)