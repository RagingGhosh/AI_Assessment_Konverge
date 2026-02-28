# SERVER — FastAPI backend: auth · rooms · messages · WebSocket · AI endpoint

from __future__ import annotations
import os, json, asyncio, uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, AsyncIterator

from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException,
    status, Query, BackgroundTasks,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from pydantic import BaseModel, Field
from jose import JWTError, jwt
import bcrypt
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import String, Text, Boolean, DateTime, ForeignKey, Integer, select, func
from dotenv import load_dotenv

load_dotenv()

from ai_bot import bot
from ml_engine import ml_engine

# ─── CONFIG ──────────────────────────────────────────────────────────────────

SECRET_KEY      = os.getenv("SECRET_KEY",      "change-me-in-production-32-chars!!")
ALGORITHM       = "HS256"
ACCESS_EXPIRES  = int(os.getenv("ACCESS_TOKEN_MINUTES", "60"))
DATABASE_URL    = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./devroom.db")
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "*")

# ─── DATABASE ────────────────────────────────────────────────────────────────

engine  = create_async_engine(DATABASE_URL, echo=False, future=True)
Session = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

class Base(DeclarativeBase): pass

class User(Base):
    __tablename__ = "users"
    id:         Mapped[str]  = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username:   Mapped[str]  = mapped_column(String(40),  unique=True,  nullable=False)
    email:      Mapped[str]  = mapped_column(String(120), unique=True,  nullable=False)
    hashed_pw:  Mapped[str]  = mapped_column(String(128), nullable=False)
    plan:       Mapped[str]  = mapped_column(String(20),  default="starter")
    is_active:  Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    messages:   Mapped[list["Message"]] = relationship("Message", back_populates="user", lazy="selectin")

class Room(Base):
    __tablename__ = "rooms"
    id:          Mapped[str]  = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name:        Mapped[str]  = mapped_column(String(60),  unique=True, nullable=False)
    description: Mapped[str]  = mapped_column(Text, default="")
    is_private:  Mapped[bool] = mapped_column(Boolean, default=False)
    language:    Mapped[str]  = mapped_column(String(30), default="any")
    created_by:  Mapped[str]  = mapped_column(String(36), ForeignKey("users.id"))
    created_at:  Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    messages:    Mapped[list["Message"]] = relationship("Message", back_populates="room", lazy="selectin")

class Message(Base):
    __tablename__ = "messages"
    id:         Mapped[str]  = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    room_id:    Mapped[str]  = mapped_column(String(36), ForeignKey("rooms.id"), nullable=False)
    user_id:    Mapped[str]  = mapped_column(String(36), ForeignKey("users.id"), nullable=True)
    username:   Mapped[str]  = mapped_column(String(40),  default="anonymous")
    content:    Mapped[str]  = mapped_column(Text, nullable=False)
    is_ai:      Mapped[bool] = mapped_column(Boolean, default=False)
    intent:     Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    room: Mapped["Room"] = relationship("Room", back_populates="messages")
    user: Mapped[Optional["User"]] = relationship("User", back_populates="messages")


# ─── SECURITY ────────────────────────────────────────────────────────────────

oauth2  = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw[:72].encode(), bcrypt.gensalt()).decode()

def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain[:72].encode(), hashed.encode())
    except Exception:
        return False

def create_token(data: dict) -> str:
    payload = data.copy()
    payload["exp"] = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_EXPIRES)
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

async def get_current_user(token: str = Depends(oauth2), db: AsyncSession = Depends(lambda: Session())) -> User:
    cred_err = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        if not user_id: raise cred_err
    except JWTError:
        raise cred_err
    async with db:
        result = await db.execute(select(User).where(User.id == user_id))
        user   = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise cred_err
    return user


# ─── SCHEMAS ─────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str = Field(min_length=3,  max_length=40)
    email:    str
    password: str = Field(min_length=8)

class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user_id:      str
    username:     str
    plan:         str

class RoomCreate(BaseModel):
    name:        str = Field(min_length=2, max_length=60)
    description: str = ""
    is_private:  bool = False
    language:    str  = "any"

class RoomOut(BaseModel):
    id: str; name: str; description: str; is_private: bool; language: str
    class Config: from_attributes = True

class MessageOut(BaseModel):
    id: str; room_id: str; username: str; content: str; is_ai: bool; intent: Optional[str]
    created_at: datetime
    class Config: from_attributes = True

class ChatRequest(BaseModel):
    message:  str = Field(min_length=1, max_length=4000)
    room_id:  str
    history:  list[dict] = []


# ─── WEBSOCKET MANAGER ───────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self._rooms: dict[str, list[WebSocket]] = {}

    def _room(self, room_id: str) -> list[WebSocket]:
        return self._rooms.setdefault(room_id, [])

    async def connect(self, ws: WebSocket, room_id: str):
        await ws.accept()
        self._room(room_id).append(ws)

    def disconnect(self, ws: WebSocket, room_id: str):
        try: self._room(room_id).remove(ws)
        except ValueError: pass

    async def broadcast(self, room_id: str, data: dict):
        payload = json.dumps(data, default=str)
        dead    = []
        for ws in self._room(room_id):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws, room_id)

    def online_count(self, room_id: str) -> int:
        return len(self._room(room_id))


manager = ConnectionManager()


# ─── APP ─────────────────────────────────────────────────────────────────────

app = FastAPI(title="DevRoom API", version="1.0.0", docs_url="/api/docs", redoc_url="/api/redoc")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with Session() as db:
        existing = await db.execute(select(func.count()).select_from(Room))
        if existing.scalar() == 0:
            seed_rooms = [
                Room(id=str(uuid.uuid4()), name="general",    description="General dev chat",            language="any",        created_by="system", is_private=False),
                Room(id=str(uuid.uuid4()), name="python",     description="Python help & code reviews",  language="python",     created_by="system", is_private=False),
                Room(id=str(uuid.uuid4()), name="javascript", description="JS / TS / Node.js",           language="javascript", created_by="system", is_private=False),
                Room(id=str(uuid.uuid4()), name="devops",     description="CI/CD, Docker, K8s, infra",   language="bash",       created_by="system", is_private=False),
                Room(id=str(uuid.uuid4()), name="ai-ml",      description="Machine learning & LLMs",     language="python",     created_by="system", is_private=False),
            ]
            db.add_all(seed_rooms)
            await db.commit()


# ─── AUTH ROUTES ─────────────────────────────────────────────────────────────

@app.post("/api/auth/register", response_model=TokenResponse)
async def register(body: RegisterRequest):
    async with Session() as db:
        exists = await db.execute(select(User).where(
            (User.email == body.email) | (User.username == body.username)
        ))
        if exists.scalar_one_or_none():
            raise HTTPException(400, "Email or username already taken")
        user = User(
            username=body.username,
            email=body.email,
            hashed_pw=hash_password(body.password),
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
    token = create_token({"sub": user.id})
    return TokenResponse(access_token=token, user_id=user.id, username=user.username, plan=user.plan)


@app.post("/api/auth/login", response_model=TokenResponse)
async def login(form: OAuth2PasswordRequestForm = Depends()):
    async with Session() as db:
        result = await db.execute(select(User).where(User.email == form.username))
        user   = result.scalar_one_or_none()
    if not user or not verify_password(form.password, user.hashed_pw):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_token({"sub": user.id})
    return TokenResponse(access_token=token, user_id=user.id, username=user.username, plan=user.plan)


@app.get("/api/auth/me")
async def me(user: User = Depends(get_current_user)):
    return {"id": user.id, "username": user.username, "email": user.email, "plan": user.plan}


# ─── ROOM ROUTES ─────────────────────────────────────────────────────────────

@app.get("/api/rooms", response_model=list[RoomOut])
async def list_rooms(include_private: bool = False, user: User = Depends(get_current_user)):
    async with Session() as db:
        q = select(Room)
        if not include_private:
            q = q.where(Room.is_private == False)
        result = await db.execute(q.order_by(Room.name))
        return result.scalars().all()


@app.post("/api/rooms", response_model=RoomOut, status_code=201)
async def create_room(body: RoomCreate, user: User = Depends(get_current_user)):
    if user.plan == "starter" and body.is_private:
        raise HTTPException(403, "Private rooms require Pro plan")
    async with Session() as db:
        exists = await db.execute(select(Room).where(Room.name == body.name))
        if exists.scalar_one_or_none():
            raise HTTPException(400, "Room name already taken")
        room = Room(**body.model_dump(), created_by=user.id)
        db.add(room)
        await db.commit()
        await db.refresh(room)
    return room


@app.get("/api/rooms/{room_id}/messages", response_model=list[MessageOut])
async def get_messages(room_id: str, limit: int = Query(50, le=200), user: User = Depends(get_current_user)):
    async with Session() as db:
        result = await db.execute(
            select(Message)
            .where(Message.room_id == room_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        msgs = result.scalars().all()
    return list(reversed(msgs))


@app.get("/api/rooms/{room_id}/online")
async def room_online(room_id: str, user: User = Depends(get_current_user)):
    return {"room_id": room_id, "online": manager.online_count(room_id)}


# ─── AI CHAT ROUTE ───────────────────────────────────────────────────────────

@app.post("/api/chat")
async def chat(body: ChatRequest, bg: BackgroundTasks, user: User = Depends(get_current_user)):

    async with Session() as db:
        room_result = await db.execute(select(Room).where(Room.id == body.room_id))
        room        = room_result.scalar_one_or_none()
        if not room:
            raise HTTPException(404, "Room not found")

        result    = await db.execute(
            select(Message)
            .where(Message.room_id == body.room_id)
            .order_by(Message.created_at.desc())
            .limit(30)
        )
        room_msgs = [{"username": m.username, "content": m.content} for m in reversed(result.scalars().all())]

    response = await bot.respond(
        user_text=body.message,
        user_id=user.id,
        conversation_history=body.history,
        room_history=room_msgs,
    )

    async def save_messages():
        async with Session() as db:
            user_msg = Message(
                room_id=body.room_id, user_id=user.id,
                username=user.username, content=body.message,
                is_ai=False, intent=response.get("analysis", {}).get("intent"),
            )
            db.add(user_msg)
            if response.get("status") == "ok":
                ai_msg = Message(
                    room_id=body.room_id, user_id=None,
                    username="DevRoom AI", content=response["message"],
                    is_ai=True,
                )
                db.add(ai_msg)
            await db.commit()
        payload = {
            "type":     "new_message",
            "username": user.username,
            "content":  body.message,
            "is_ai":    False,
        }
        await manager.broadcast(body.room_id, payload)
        if response.get("status") == "ok":
            await manager.broadcast(body.room_id, {
                "type":     "ai_response",
                "username": "DevRoom AI",
                "content":  response["message"],
                "is_ai":    True,
                "analysis": response.get("analysis", {}),
            })

    bg.add_task(save_messages)
    return response


# ─── STREAMING AI ROUTE ──────────────────────────────────────────────────────

@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest, user: User = Depends(get_current_user)):

    async with Session() as db:
        result    = await db.execute(
            select(Message)
            .where(Message.room_id == body.room_id)
            .order_by(Message.created_at.desc())
            .limit(30)
        )
        room_msgs = [{"username": m.username, "content": m.content} for m in reversed(result.scalars().all())]

    async def event_stream() -> AsyncIterator[str]:
        collected = ""
        async for chunk in bot.stream_respond(
            user_text=body.message,
            user_id=user.id,
            conversation_history=body.history,
            room_history=room_msgs,
        ):
            data = json.loads(chunk)
            if data.get("type") == "token":
                collected += data["token"]
            yield f"data: {chunk}\n\n"

        if collected:
            async with Session() as db:
                db.add(Message(room_id=body.room_id, user_id=None, username="DevRoom AI", content=collected, is_ai=True))
                await db.commit()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ─── ML ANALYSE ROUTE ────────────────────────────────────────────────────────

@app.post("/api/ml/analyse")
async def analyse_message(body: dict, user: User = Depends(get_current_user)):
    text     = body.get("text", "")
    analysis = ml_engine.analyse(text)
    return analysis.__dict__


@app.post("/api/ml/review-code")
async def review_code(body: dict, user: User = Depends(get_current_user)):
    code   = body.get("code", "")
    result = ml_engine.review_code(code)
    return {
        "language":        result.language,
        "issues":          result.issues,
        "complexity_score": result.complexity_score,
        "suggestions":     result.suggestions,
        "has_syntax_errors": result.has_syntax_errors,
    }


# ─── WEBSOCKET ───────────────────────────────────────────────────────────────

@app.websocket("/ws/{room_id}")
async def websocket_room(ws: WebSocket, room_id: str, token: str = Query(...)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
    except JWTError:
        await ws.close(code=1008)
        return

    async with Session() as db:
        result = await db.execute(select(User).where(User.id == user_id))
        user   = result.scalar_one_or_none()
    if not user:
        await ws.close(code=1008)
        return

    await manager.connect(ws, room_id)
    await manager.broadcast(room_id, {
        "type":     "presence",
        "event":    "join",
        "username": user.username,
        "online":   manager.online_count(room_id),
    })

    try:
        while True:
            data = await ws.receive_text()
            msg  = json.loads(data)

            if msg.get("type") == "message":
                content = msg.get("content", "").strip()
                if not content:
                    continue

                analysis = ml_engine.analyse(content)

                async with Session() as db:
                    record = Message(
                        room_id=room_id, user_id=user.id,
                        username=user.username, content=content,
                        is_ai=False, intent=analysis.intent,
                    )
                    db.add(record)
                    await db.commit()
                    await db.refresh(record)

                await manager.broadcast(room_id, {
                    "type":     "message",
                    "id":       record.id,
                    "username": user.username,
                    "content":  content,
                    "is_ai":    False,
                    "intent":   analysis.intent,
                    "urgency":  analysis.urgency,
                    "tags":     analysis.suggested_tags,
                    "ts":       record.created_at.isoformat(),
                })

            elif msg.get("type") == "ai_request":
                content = msg.get("content", "").strip()
                if not content:
                    continue

                async with Session() as db:
                    result    = await db.execute(
                        select(Message).where(Message.room_id == room_id)
                        .order_by(Message.created_at.desc()).limit(20)
                    )
                    room_msgs = [{"username": m.username, "content": m.content} for m in reversed(result.scalars().all())]

                await ws.send_text(json.dumps({"type": "ai_typing", "status": True}))

                response = await bot.respond(
                    user_text=content, user_id=user.id,
                    conversation_history=[], room_history=room_msgs,
                )

                if response.get("status") == "ok":
                    async with Session() as db:
                        ai_rec = Message(
                            room_id=room_id, user_id=None,
                            username="DevRoom AI", content=response["message"],
                            is_ai=True,
                        )
                        db.add(ai_rec)
                        await db.commit()
                        await db.refresh(ai_rec)

                    await manager.broadcast(room_id, {
                        "type":     "ai_response",
                        "id":       ai_rec.id,
                        "username": "DevRoom AI",
                        "content":  response["message"],
                        "is_ai":    True,
                        "analysis": response.get("analysis", {}),
                        "ts":       ai_rec.created_at.isoformat(),
                    })
                else:
                    await ws.send_text(json.dumps({"type": "error", "message": response.get("message", "Error")}))

                await ws.send_text(json.dumps({"type": "ai_typing", "status": False}))

            elif msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))

    except WebSocketDisconnect:
        manager.disconnect(ws, room_id)
        await manager.broadcast(room_id, {
            "type":     "presence",
            "event":    "leave",
            "username": user.username,
            "online":   manager.online_count(room_id),
        })


# ─── HEALTH ──────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "1.0.0", "service": "DevRoom API"}


# ─── ENTRYPOINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
