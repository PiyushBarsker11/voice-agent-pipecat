import json, os, re, time
from pathlib import Path

LOG = Path(os.getenv("LOG_FILE", Path(__file__).resolve().parent.parent / "results" / "turns.jsonl"))

def mask(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.\w+", "<email>", text)
    text = re.sub(r"\d{4,}", "<number>", text)
    words = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)"
    return re.sub(rf"\b{words}(?:\s+{words}){{3,}}\b", "<number>", text, flags=re.I)

def log(**row):
    LOG.parent.mkdir(exist_ok=True)
    for k in ("user", "bot"):
        if k in row:
            row[k] = mask(row[k])
    with LOG.open("a") as f:
        f.write(json.dumps({"ts": time.time(), **row}) + "\n")
