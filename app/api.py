"""REST API (FastAPI): login with password + TOTP, then ask questions."""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .auth import store
from .config import settings
from .graph import ask
from .ingest import build_index
from .retriever import reset_store
from .tracing import init_tracing, log_tokens, request_scope


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_tracing()
    yield


app = FastAPI(title="HR Policy Assistant", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins), allow_methods=["POST"],
                   allow_headers=["Authorization", "Content-Type"])


class LoginIn(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=128)


class MfaIn(BaseModel):
    ticket: str
    code: str = Field(pattern=r"^\d{6}$")


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def user_from_token(authorization: str = Header(...)):
    try:
        return store.current_user(authorization.removeprefix("Bearer ").strip())
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.post("/login")
def login(body: LoginIn) -> dict:
    try:
        return {"mfa_ticket": store.login(body.username, body.password)}
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.post("/mfa/verify")
def mfa(body: MfaIn) -> dict:
    try:
        return {"token": store.verify_mfa(body.ticket, body.code)}
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.post("/ask")
def ask_question(body: AskIn, user=Depends(user_from_token)) -> dict:
    with request_scope(user.username) as request_id:
        result = ask(body.question)
        log_tokens(request_id, result.get("usage"))
        return result


@app.post("/admin/reindex")
def reindex(authorization: str = Header(...)) -> dict:
    """Admins only: rebuild the vector index after HR uploads new policy PDFs."""
    try:
        store.current_user(authorization.removeprefix("Bearer ").strip(), role="admin")
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    chunks = build_index()
    reset_store()
    return {"chunks": chunks}
