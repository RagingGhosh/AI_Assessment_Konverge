# DevRoom Backend — AI-Powered Dev Chat Rooms (PS-03)

## Architecture

```
devroom-backend/
├── server.py        # FastAPI app — auth, rooms, messages, WebSocket
├── ai_bot.py        # Claude-powered AI bot with streaming, caching, rate limiting
├── ml_engine.py     # ML pipeline — intent classification, code detection, static analysis
├── requirements.txt
└── .env.example
```

---

## Setup

```bash
cp .env.example .env
# Fill in your ANTHROPIC_API_KEY and SECRET_KEY

pip install -r requirements.txt

python server.py
# API at http://localhost:8000
# Docs at http://localhost:8000/api/docs
```

---

## API Reference

### Auth
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/auth/register` | Register `{username, email, password}` |
| POST | `/api/auth/login` | Login (OAuth2 form: email + password) |
| GET  | `/api/auth/me` | Current user info |

### Rooms
| Method | Path | Description |
|--------|------|-------------|
| GET  | `/api/rooms` | List public rooms |
| POST | `/api/rooms` | Create a room |
| GET  | `/api/rooms/{id}/messages` | Fetch room history |
| GET  | `/api/rooms/{id}/online` | Online user count |

### AI Chat
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/chat` | Send message, get AI response |
| POST | `/api/chat/stream` | Streaming AI response (SSE) |

### ML
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/ml/analyse` | Analyse message `{text}` |
| POST | `/api/ml/review-code` | Static code review `{code}` |

### WebSocket
```
ws://localhost:8000/ws/{room_id}?token=<jwt>
```

**Send:**
```json
{"type": "message",    "content": "How do I fix this null pointer?"}
{"type": "ai_request", "content": "Review this code: ```python ...```"}
{"type": "ping"}
```

**Receive:**
```json
{"type": "message",    "username": "alex", "content": "...", "intent": "bug_fix", "urgency": "high", "tags": ["#python","#bug"]}
{"type": "ai_response","username": "DevRoom AI", "content": "...", "analysis": {...}}
{"type": "ai_typing",  "status": true}
{"type": "presence",   "event": "join", "username": "alex", "online": 3}
{"type": "pong"}
```

---

## Frontend Integration

In your HTML frontend, replace the hardcoded `sendMsg()` function:

```javascript
const WS_URL  = "ws://localhost:8000/ws";
const API_URL = "http://localhost:8000/api";
let token     = localStorage.getItem("dr_token");
let ws        = null;

async function login(email, password) {
  const fd = new FormData();
  fd.append("username", email);
  fd.append("password", password);
  const res  = await fetch(`${API_URL}/auth/login`, {method:"POST", body:fd});
  const data = await res.json();
  token = data.access_token;
  localStorage.setItem("dr_token", token);
}

function connectRoom(roomId) {
  ws = new WebSocket(`${WS_URL}/${roomId}?token=${token}`);
  ws.onmessage = (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === "message" || msg.type === "ai_response") renderMessage(msg);
    if (msg.type === "ai_typing") showTypingIndicator(msg.status);
  };
}

function sendMessage(content, roomId) {
  if (content.startsWith("/ai ")) {
    ws.send(JSON.stringify({type:"ai_request", content: content.slice(4)}));
  } else {
    ws.send(JSON.stringify({type:"message", content}));
  }
}
```

---

## ML Engine

The `MLEngine` runs **entirely locally** (no API cost):

- **Intent Classification** — TF-IDF + Logistic Regression, 20 intents (bug_fix, code_review, optimization, etc.)
- **Language Detection** — Regex heuristics + Pygments fallback across 11 languages
- **Code Extraction** — Fenced blocks, inline code, indented blocks
- **Error Detection** — 20+ error keyword patterns
- **Urgency Scoring** — Signal-based urgency (low/medium/high)
- **Static Code Analysis** — Detects security issues, performance anti-patterns, quality smells
- **Tag Suggestion** — Auto-suggests room tags per intent + language

---

## AI Bot Features

- **Context-aware** — Sends last 8 room messages + ML analysis to Claude
- **Streaming** — SSE streaming via `/api/chat/stream`
- **Caching** — MD5-keyed response cache (5 min TTL, 500 entries)
- **Rate Limiting** — 30 requests/minute per user (in-memory bucket)
- **Code Review** — ML pre-scan injected into AI prompt for richer reviews
- **Model** — `claude-3-5-sonnet-20241022` (best coding performance)
