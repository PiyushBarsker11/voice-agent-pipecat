"""Config loading, intent classifier and digit parsing. The conversation logic is in graph.py."""
import json, re
from dataclasses import dataclass
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())}
WORDS["oh"] = "0"

def extract_digits(text: str, n: int):
    """'one two 3 four' -> '1234'. Returns None unless exactly n digits are present."""
    tokens = re.findall(r"\d|[a-z]+", text.lower())
    digits = "".join(t if t.isdigit() else WORDS.get(t, "") for t in tokens)
    return digits if len(digits) == n else None

class Bot:
    def __init__(self, cfg: dict):
        self.cfg, self.intents = cfg, cfg["intents"]
        x = [e for spec in self.intents.values() for e in spec["examples"]]
        y = [name for name, spec in self.intents.items() for _ in spec["examples"]]
        features = make_union(TfidfVectorizer(ngram_range=(1, 2)),
                              TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))
        self.model = make_pipeline(features, LogisticRegression(C=20, max_iter=2000)).fit(x, y)

    def classify(self, text: str):
        probs = self.model.predict_proba([text.lower().strip()])[0]
        i = probs.argmax()
        name, p = self.model.classes_[i], float(probs[i])
        return (name if p >= self.cfg["confidence_threshold"] else "fallback"), p

def load_bots():
    return {p.stem: Bot(json.loads(p.read_text())) for p in CONFIG_DIR.glob("*.json")}

@dataclass
class Turn:
    text: str
    intent: str
    confidence: float
    escalate: bool = False
    end: bool = False
