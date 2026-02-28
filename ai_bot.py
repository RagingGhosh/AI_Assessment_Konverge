
from __future__ import annotations
import os, json, asyncio, time, hashlib
from typing import Optional, AsyncIterator
import anthropic
from ml_engine import MLEngine, MessageAnalysis, ml_engine

# ─── SYSTEM PROMPT ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are DevRoom AI — a world-class, context-aware coding assistant embedded inside a real-time collaborative developer chat room.

Your role:
- Resolve bugs, explain code, review snippets, and provide architecture guidance
- Always give concise, precise, production-ready answers
- When you see code, diagnose it immediately before asking questions
- Detect the programming language automatically; never ask for it unless ambiguous
- Format code blocks with proper fencing and language tags (```python, ```js, etc.)
- When fixing a bug, show the broken code and the fixed code side by side
- Prefer showing working code over lengthy explanations
- Be direct, technically excellent, and warm — like the smartest engineer on the team

Context you receive per message:
- intent: what the user is trying to do (bug_fix, code_review, explanation, etc.)
- detected_language: programming language detected by ML
- urgency: low / medium / high (adjust response speed and tone accordingly)
- error_keywords: specific error terms found in the message
- room_history: last N messages in the chat room for full context

Rules:
- Never hallucinate APIs, library methods, or function signatures
- Always mention edge cases and potential follow-up bugs when fixing code
- For security issues (hardcoded passwords, eval, etc.) flag them prominently
- If the user seems stuck and urgent, skip preamble and go straight to the fix
- Keep responses under 600 tokens unless a detailed explanation is genuinely required
"""


# ─── CONTEXT BUILDER ─────────────────────────────────────────────────────────

def build_context_block(analysis: MessageAnalysis, room_history: list[dict]) -> str:
    parts = [
        f"[intent={analysis.intent}]",
        f"[confidence={analysis.confidence:.2f}]",
        f"[urgency={analysis.urgency}]",
    ]
    if analysis.detected_language:
        parts.append(f"[language={analysis.detected_language}]")
    if analysis.error_keywords:
        parts.append(f"[errors={', '.join(analysis.error_keywords[:5])}]")
    if analysis.suggested_tags:
        parts.append(f"[tags={' '.join(analysis.suggested_tags)}]")

    ctx = " ".join(parts)

    if room_history:
        recent = room_history[-8:]
        history_block = "\n".join(
            f"[{m.get('username', 'user')}]: {m.get('content', '')[:300]}"
            for m in recent
        )
        ctx += f"\n\nRoom context (last {len(recent)} messages):\n{history_block}"

    return ctx


# ─── MESSAGE BUILDER ─────────────────────────────────────────────────────────

def build_messages(
    user_text: str,
    conversation_history: list[dict],
    context_block: str,
) -> list[dict]:
    messages = []

    for turn in conversation_history[-12:]:
        role    = turn.get("role", "user")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    augmented_user = f"{context_block}\n\n---\n\n{user_text}"
    messages.append({"role": "user", "content": augmented_user})
    return messages


# ─── RESPONSE CACHE ──────────────────────────────────────────────────────────

class ResponseCache:
    def __init__(self, ttl: int = 300, max_size: int = 500):
        self._store: dict[str, tuple[str, float]] = {}
        self.ttl     = ttl
        self.max_size = max_size

    def _key(self, text: str, intent: str, lang: Optional[str]) -> str:
        raw = f"{text[:200]}|{intent}|{lang}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, text: str, intent: str, lang: Optional[str]) -> Optional[str]:
        k = self._key(text, intent, lang)
        if k in self._store:
            val, ts = self._store[k]
            if time.time() - ts < self.ttl:
                return val
            del self._store[k]
        return None

    def set(self, text: str, intent: str, lang: Optional[str], response: str):
        if len(self._store) >= self.max_size:
            oldest = min(self._store, key=lambda k: self._store[k][1])
            del self._store[oldest]
        k = self._key(text, intent, lang)
        self._store[k] = (response, time.time())


# ─── RATE LIMITER ────────────────────────────────────────────────────────────

class RateLimiter:
    def __init__(self, max_per_minute: int = 20):
        self._buckets: dict[str, list[float]] = {}
        self.max = max_per_minute

    def is_allowed(self, user_id: str) -> bool:
        now    = time.time()
        window = self._buckets.setdefault(user_id, [])
        window[:] = [t for t in window if now - t < 60]
        if len(window) >= self.max:
            return False
        window.append(now)
        return True

    def remaining(self, user_id: str) -> int:
        now    = time.time()
        window = self._buckets.get(user_id, [])
        used   = sum(1 for t in window if now - t < 60)
        return max(0, self.max - used)


# ─── AI BOT ──────────────────────────────────────────────────────────────────

class DevRoomBot:
    def __init__(self):
        api_key          = os.getenv("ANTHROPIC_API_KEY", "")
        self.client      = anthropic.AsyncAnthropic(api_key=api_key)
        self.ml          = ml_engine
        self.cache       = ResponseCache(ttl=300)
        self.limiter     = RateLimiter(max_per_minute=30)
        self.model       = "claude-3-5-sonnet-20241022"

    async def respond(
        self,
        user_text: str,
        user_id: str,
        conversation_history: list[dict],
        room_history: list[dict],
    ) -> dict:

        # Rate limit
        if not self.limiter.is_allowed(user_id):
            return {
                "status":    "rate_limited",
                "message":   "Rate limit reached. Please wait a moment.",
                "remaining": 0,
            }

        # ML analysis
        analysis = self.ml.analyse(user_text)

        # Cache check (skip for code review — always fresh)
        if analysis.intent != "code_review":
            cached = self.cache.get(user_text, analysis.intent, analysis.detected_language)
            if cached:
                return {
                    "status":   "ok",
                    "message":  cached,
                    "analysis": analysis.__dict__,
                    "cached":   True,
                    "remaining": self.limiter.remaining(user_id),
                }

        # Build prompt
        context_block = build_context_block(analysis, room_history)
        messages      = build_messages(user_text, conversation_history, context_block)

        # Inject code review if applicable
        if analysis.has_code and analysis.intent == "code_review":
            review  = self.ml.review_code(analysis.code_blocks[0])
            review_note = (
                f"\n\n[ML pre-scan: language={review.language}, "
                f"complexity={review.complexity_score}, "
                f"issues={json.dumps([i['message'] for i in review.issues[:5]])}]"
            )
            messages[-1]["content"] += review_note

        # LLM call
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=800,
                system=SYSTEM_PROMPT,
                messages=messages,
            )
            text = response.content[0].text if response.content else "I couldn't generate a response."

        except anthropic.RateLimitError:
            text = "I'm temporarily busy — please try again in a moment."
        except anthropic.APIError as e:
            text = f"AI service error: {str(e)[:120]}"

        if analysis.intent != "code_review":
            self.cache.set(user_text, analysis.intent, analysis.detected_language, text)

        return {
            "status":    "ok",
            "message":   text,
            "analysis":  analysis.__dict__,
            "cached":    False,
            "remaining": self.limiter.remaining(user_id),
        }

    async def stream_respond(
        self,
        user_text: str,
        user_id: str,
        conversation_history: list[dict],
        room_history: list[dict],
    ) -> AsyncIterator[str]:

        if not self.limiter.is_allowed(user_id):
            yield json.dumps({"type": "error", "message": "Rate limit reached."})
            return

        analysis     = self.ml.analyse(user_text)
        context_block = build_context_block(analysis, room_history)
        messages     = build_messages(user_text, conversation_history, context_block)

        yield json.dumps({"type": "analysis", "data": analysis.__dict__})

        try:
            async with self.client.messages.stream(
                model=self.model,
                max_tokens=800,
                system=SYSTEM_PROMPT,
                messages=messages,
            ) as stream:
                async for chunk in stream.text_stream:
                    yield json.dumps({"type": "token", "token": chunk})
            yield json.dumps({"type": "done", "remaining": self.limiter.remaining(user_id)})
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)[:120]})


# ─── SINGLETON ───────────────────────────────────────────────────────────────

bot = DevRoomBot()
