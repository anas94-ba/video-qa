"""FastAPI app. Every failure is returned as {"error": {"code", "message"}}."""
import logging
from typing import Literal

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import config, rag
from .errors import AppError
from .ratelimit import RateLimiter, client_ip
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("askvideo")
app = FastAPI(title="Ask Video")


def error_response(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(AppError)
async def on_app_error(_: Request, exc: AppError):
    return error_response(exc.code, exc.message, exc.status)


@app.exception_handler(RequestValidationError)
async def on_validation_error(_: Request, exc: RequestValidationError):
    return error_response("INVALID_REQUEST", "Invalid input. Check the link and the question length.", 422)


@app.exception_handler(StarletteHTTPException)
async def on_http_error(_: Request, exc: StarletteHTTPException):
    return error_response(f"HTTP_{exc.status_code}", str(exc.detail), exc.status_code)


@app.exception_handler(Exception)
async def on_unexpected(_: Request, exc: Exception):
    log.exception("Unhandled error")
    return error_response("INTERNAL", "Unexpected server error. See the server logs.", 500)


class IndexReq(BaseModel):
    url: str = Field(min_length=1, max_length=300)


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class AskReq(BaseModel):
    video_id: str = Field(pattern=r"^[A-Za-z0-9_-]{11}$")
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    history: list[HistoryItem] = Field(default_factory=list)

    @field_validator("history", mode="before")
    @classmethod
    def keep_recent_history(cls, value):
        # Older turns are never used, so trim instead of rejecting long conversations.
        if isinstance(value, list):
            return value[-config.MAX_HISTORY:]
        return value

index_limiter = RateLimiter(config.RATE_LIMIT_INDEX_PER_HOUR, 3600)
ask_limiter = RateLimiter(config.RATE_LIMIT_ASK_PER_MINUTE, 60)


def limit_index(request: Request) -> None:
    index_limiter.check(client_ip(request))


def limit_ask(request: Request) -> None:
    ask_limiter.check(client_ip(request))

@app.post("/api/index", dependencies=[Depends(limit_index)])
def index_video(req: IndexReq):
    return rag.index_video(req.url)


@app.post("/api/ask", dependencies=[Depends(limit_ask)])
def ask(req: AskReq):
    question = req.question.strip()
    if not question:
        raise AppError("INVALID_REQUEST", "The question is empty.", 422)
    return rag.answer_question(req.video_id, question, [h.model_dump() for h in req.history])


@app.get("/api/health")
def health():
        return {"ok": True, "gemini_key_configured": bool(config.api_key()), "demo_mode": config.DEMO_MODE}


@app.get("/")
def home():
    return FileResponse(config.STATIC_DIR / "index.html")

app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")