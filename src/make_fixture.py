from utils import build_chunk
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
FOLDER_PATH = ROOT / "data" / "papers"
JSON_PATH = ROOT / "results" / "fixture.json"

#build and load index
combined_texts = {}
paths = list(Path(FOLDER_PATH).glob("*.pdf"))
for path in paths:
    doc_id = path.stem
    documents, page_count = build_chunk(path, doc_id)

    combined_texts[doc_id] = [
        {
            "text": document.page_content,
            "metadata": document.metadata,
        }
        for document in documents
    ]

JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(combined_texts, f, indent=2, ensure_ascii=False)

