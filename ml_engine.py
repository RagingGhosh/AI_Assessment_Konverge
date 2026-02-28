# ML ENGINE — intent classification · code language detection · smart suggestions

from __future__ import annotations
import re, time, hashlib, numpy as np
from dataclasses import dataclass, field
from typing import Optional
from pygments.lexers import guess_lexer
from pygments.util import ClassNotFound
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import tiktoken


# ─── DATA STRUCTURES ───────────────────────────────────────────────────────────

@dataclass
class MessageAnalysis:
    intent: str
    confidence: float
    detected_language: Optional[str]
    has_code: bool
    code_blocks: list[str]
    token_count: int
    suggested_tags: list[str]
    urgency: str
    error_keywords: list[str]


@dataclass
class CodeReviewResult:
    language: str
    issues: list[dict]
    complexity_score: float
    suggestions: list[str]
    has_syntax_errors: bool


# ─── INTENT CLASSIFICATION ────────────────────────────────────────────────────

INTENT_TRAINING_DATA = [
    ("fix this bug error exception crash", "bug_fix"),
    ("how do I implement this function code", "code_help"),
    ("explain what this does mean", "explanation"),
    ("review my code check quality", "code_review"),
    ("best practice pattern architecture", "best_practice"),
    ("error undefined null reference", "bug_fix"),
    ("optimize performance faster memory", "optimization"),
    ("debug breakpoint stack trace", "debugging"),
    ("test unit integration coverage", "testing"),
    ("deploy production docker kubernetes", "devops"),
    ("hello hi thanks ok sounds good", "general_chat"),
    ("npm install pip install package", "dependency"),
    ("git commit push pull merge conflict", "version_control"),
    ("async await promise callback thread", "concurrency"),
    ("regex pattern match search", "regex_help"),
    ("database query sql orm", "database"),
    ("api rest endpoint fetch request", "api_help"),
    ("security auth token jwt", "security"),
    ("types typescript interface type error", "type_help"),
    ("refactor clean code rewrite", "refactoring"),
]

class IntentClassifier:
    def __init__(self):
        texts, labels = zip(*INTENT_TRAINING_DATA)
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000, sublinear_tf=True)),
            ("clf",   LogisticRegression(max_iter=400, C=1.5, solver="lbfgs")),
        ])
        self.pipeline.fit(list(texts), list(labels))

    def predict(self, text: str) -> tuple[str, float]:
        clean = text.lower().strip()
        proba = self.pipeline.predict_proba([clean])[0]
        idx   = np.argmax(proba)
        label = self.pipeline.classes_[idx]
        conf  = float(proba[idx])
        return label, conf


# ─── LANGUAGE DETECTION ──────────────────────────────────────────────────────

LANGUAGE_PATTERNS: dict[str, list[str]] = {
    "python":     [r"\bdef\b", r"\bimport\b", r"\bprint\(", r":\s*$", r"\bself\b", r"#.*$"],
    "javascript": [r"\bconst\b", r"\blet\b", r"\bvar\b", r"=>", r"console\.log", r"require\("],
    "typescript": [r":\s*(string|number|boolean|any|void|never)\b", r"\binterface\b", r"\btype\b", r"<T>"],
    "java":       [r"\bpublic\s+class\b", r"\bSystem\.out\b", r"\bimport\s+java\.", r"@Override"],
    "cpp":        [r"#include\s*<", r"\bstd::", r"\bcout\b", r"->"],
    "rust":       [r"\bfn\b", r"\blet\s+mut\b", r"\bimpl\b", r"println!", r"->"],
    "go":         [r"\bfunc\b", r"\bpackage\b", r"fmt\.Print", r":="],
    "sql":        [r"\bSELECT\b", r"\bFROM\b", r"\bWHERE\b", r"\bINSERT\b", r"\bJOIN\b"],
    "bash":       [r"#!/bin/(bash|sh)", r"\$\{", r"\becho\b", r"\bexport\b", r"\bgrep\b"],
    "html":       [r"<html", r"<div", r"<script", r"</"],
    "css":        [r"\{[\s\n]*[a-z-]+\s*:", r"@media", r"px;", r"rgba\("],
}

def detect_language(code: str) -> Optional[str]:
    scores: dict[str, int] = {}
    for lang, patterns in LANGUAGE_PATTERNS.items():
        hit = sum(1 for p in patterns if re.search(p, code, re.MULTILINE | re.IGNORECASE))
        if hit: scores[lang] = hit
    if scores:
        return max(scores, key=scores.get)
    try:
        lexer = guess_lexer(code)
        name  = lexer.name.lower()
        return name.split()[0] if name != "text only" else None
    except ClassNotFound:
        return None


# ─── CODE EXTRACTION ─────────────────────────────────────────────────────────

CODE_FENCE_RE = re.compile(r"```[\w]*\n?(.*?)```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
INDENTED_CODE_RE = re.compile(r"(?:^    .+$\n?){2,}", re.MULTILINE)

def extract_code_blocks(text: str) -> list[str]:
    blocks = CODE_FENCE_RE.findall(text)
    if not blocks:
        blocks = [m.group(1) for m in INLINE_CODE_RE.finditer(text) if len(m.group(1)) > 20]
    if not blocks:
        blocks = INDENTED_CODE_RE.findall(text)
    return [b.strip() for b in blocks if b.strip()]


# ─── ERROR PATTERN DETECTION ─────────────────────────────────────────────────

ERROR_KEYWORDS = [
    "error", "exception", "traceback", "undefined", "null", "nan",
    "typeerror", "syntaxerror", "indexerror", "keyerror", "attributeerror",
    "segfault", "segmentation fault", "stack overflow", "out of memory",
    "cannot read", "is not a function", "unexpected token", "failed",
    "crash", "panic", "uncaught", "unhandled", "not defined", "eof",
]

def find_error_keywords(text: str) -> list[str]:
    lower = text.lower()
    return [kw for kw in ERROR_KEYWORDS if kw in lower]


# ─── URGENCY SCORING ─────────────────────────────────────────────────────────

URGENT_SIGNALS = ["urgent", "asap", "deadline", "stuck", "broken", "production", "critical", "blocker", "help!!"]

def score_urgency(text: str) -> str:
    lower = text.lower()
    hits  = sum(1 for s in URGENT_SIGNALS if s in lower)
    excl  = text.count("!")
    if hits >= 2 or excl >= 3:   return "high"
    if hits == 1 or excl >= 1:   return "medium"
    return "low"


# ─── TAG SUGGESTION ──────────────────────────────────────────────────────────

TAG_MAP: dict[str, list[str]] = {
    "bug_fix":        ["#bug", "#help-needed"],
    "code_help":      ["#code-help"],
    "code_review":    ["#review"],
    "optimization":   ["#performance"],
    "debugging":      ["#debug"],
    "testing":        ["#testing"],
    "devops":         ["#devops"],
    "database":       ["#db"],
    "api_help":       ["#api"],
    "security":       ["#security"],
    "concurrency":    ["#async"],
    "best_practice":  ["#architecture"],
    "version_control":["#git"],
}

def suggest_tags(intent: str, language: Optional[str]) -> list[str]:
    tags = TAG_MAP.get(intent, [])
    if language:
        tags = [f"#{language}"] + tags
    return tags[:4]


# ─── TOKENIZER ───────────────────────────────────────────────────────────────

try:
    _enc = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))
except Exception:
    def count_tokens(text: str) -> int:
        return len(text.split())


# ─── CODE STATIC ANALYSIS ────────────────────────────────────────────────────

COMPLEXITY_SIGNALS = [
    r"\bfor\b", r"\bwhile\b", r"\bif\b", r"\belif\b",
    r"\belse\b", r"\btry\b", r"\bexcept\b", r"\bswitch\b",
    r"\bcase\b", r"\bcatch\b", r"\brecursi",
]

COMMON_ISSUES: list[tuple[str, str, str]] = [
    (r"\beval\(", "security",    "Avoid eval() — arbitrary code execution risk"),
    (r"SELECT \*",  "performance", "Avoid SELECT * — specify columns explicitly"),
    (r"console\.log", "quality",  "Remove debug console.log before production"),
    (r"TODO|FIXME|HACK", "quality", "Unresolved TODO/FIXME/HACK found"),
    (r"password\s*=\s*['\"]", "security", "Hardcoded password detected"),
    (r"http://", "security", "Use HTTPS instead of HTTP"),
    (r"\bprint\(", "quality", "Consider using a logger instead of print()"),
    (r"except\s*:", "quality", "Bare except clause — catch specific exceptions"),
    (r"== null", "quality", "Prefer strict equality (=== null) in JS/TS"),
    (r"0\.0\.0\.0", "security", "Binding to 0.0.0.0 exposes all interfaces"),
]

def analyze_code(code: str) -> CodeReviewResult:
    language = detect_language(code) or "unknown"
    issues   = []
    for pattern, category, message in COMMON_ISSUES:
        if re.search(pattern, code, re.IGNORECASE):
            issues.append({"category": category, "message": message})

    lines      = code.split("\n")
    complexity = sum(1 for p in COMPLEXITY_SIGNALS for l in lines if re.search(p, l, re.IGNORECASE))
    complexity_score = min(1.0, complexity / max(len(lines), 1))

    suggestions = []
    if len(lines) > 50:
        suggestions.append("Consider splitting this into smaller functions")
    if complexity_score > 0.3:
        suggestions.append("High cyclomatic complexity — simplify branching logic")
    if language == "python" and "import *" in code:
        suggestions.append("Avoid wildcard imports — use explicit names")

    has_syntax_errors = bool(re.search(r"SyntaxError|unexpected indent|invalid syntax", code))

    return CodeReviewResult(
        language=language,
        issues=issues,
        complexity_score=round(complexity_score, 3),
        suggestions=suggestions,
        has_syntax_errors=has_syntax_errors,
    )


# ─── MAIN ANALYSER FACADE ────────────────────────────────────────────────────

class MLEngine:
    def __init__(self):
        self.intent_clf = IntentClassifier()
        self._cache: dict[str, MessageAnalysis] = {}

    def analyse(self, text: str) -> MessageAnalysis:
        key = hashlib.md5(text.encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]

        intent, confidence = self.intent_clf.predict(text)
        code_blocks        = extract_code_blocks(text)
        has_code           = len(code_blocks) > 0

        detected_language  = None
        if has_code:
            detected_language = detect_language(code_blocks[0])
        else:
            for lang, patterns in LANGUAGE_PATTERNS.items():
                if sum(1 for p in patterns if re.search(p, text, re.IGNORECASE)) >= 2:
                    detected_language = lang
                    break

        result = MessageAnalysis(
            intent=intent,
            confidence=round(confidence, 4),
            detected_language=detected_language,
            has_code=has_code,
            code_blocks=code_blocks,
            token_count=count_tokens(text),
            suggested_tags=suggest_tags(intent, detected_language),
            urgency=score_urgency(text),
            error_keywords=find_error_keywords(text),
        )

        if len(self._cache) < 2000:
            self._cache[key] = result
        return result

    def review_code(self, code: str) -> CodeReviewResult:
        return analyze_code(code)


ml_engine = MLEngine()
