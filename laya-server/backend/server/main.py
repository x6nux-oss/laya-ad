import hashlib
import hmac
import logging
import secrets
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import jev
from .config import Settings
from .database import Database, utc_now
from .schemas import CreateKeyRequest, LoginRequest
from .usage_writer import UsageEvent, UsageWriter

logger = logging.getLogger(__name__)
SESSION_COOKIE = "laya_session"
CSRF_COOKIE = "laya_csrf"
RELEASE_DATES = {jev.MODEL_ID: "2026-12-24", jev.V32_MODEL_ID: "2026-12-23", jev.V30_MODEL_ID: "2026-12-20"}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    db = Database(settings.database_path)
    db.initialize()
    usage_writer = UsageWriter(db)
    engine = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal engine
        from .jev_release import prepare_release

        usage_writer.start()
        try:
            engine = await run_in_threadpool(prepare_release, settings.model_dir, settings.device)
            yield
        finally:
            engine = None
            # Joining a slow writer must not block the event loop.
            await run_in_threadpool(usage_writer.stop)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    hasher = PasswordHasher()

    @app.exception_handler(RequestValidationError)
    def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        is_jev = (request.url.path in ("/v1/systemone", "/internal/playground") and isinstance(exc.body, dict)
                  and exc.body.get("model") in tuple(RELEASE_DATES))
        public_jev = is_jev and request.url.path == "/v1/systemone"
        fields = []
        for item in exc.errors():
            location = ["<invalid>" if isinstance(part, str) and ("\ufffd" in part or not jev.valid_utf8(part))
                        else part for part in item["loc"]]
            if is_jev and item["type"] == "string_unicode" and location[1:2] in (["state"], ["questions"]):
                return JSONResponse(status_code=400, content={"detail": {
                    "code": "invalid_request", "message": jev.INVALID_UTF8,
                }})
            message = item["msg"]
            if is_jev and item["type"] == "union_tag_invalid":
                message = "Expected choice, noul or score"
            fields.append({"loc": location, "type": item["type"], "msg" if public_jev else "message": message})
        if public_jev:
            return JSONResponse(status_code=422, content={"detail": fields})
        return JSONResponse(status_code=422, content={"detail": {
            "code": "VALIDATION_ERROR", "message": "Request validation failed", "errors": fields,
        }})

    def current_session(request: Request) -> str:
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            raise error(401, "UNAUTHENTICATED", "Sign in required")
        with db.connect() as connection:
            row = connection.execute(
                "SELECT digest FROM sessions WHERE digest=? AND expires_at>?",
                (digest(token), utc_now()),
            ).fetchone()
        if row is None:
            raise error(401, "UNAUTHENTICATED", "Sign in required")
        return token

    Session = Annotated[str, Depends(current_session)]

    def require_csrf(request: Request, session: Session, x_csrf_token: Annotated[str | None, Header()] = None) -> None:
        cookie = request.cookies.get(CSRF_COOKIE)
        if not cookie or not x_csrf_token or not hmac.compare_digest(cookie, x_csrf_token):
            raise error(403, "CSRF_INVALID", "CSRF token is invalid")
        with db.connect() as connection:
            row = connection.execute("SELECT csrf_digest FROM sessions WHERE digest=?", (digest(session),)).fetchone()
        if row is None or not hmac.compare_digest(row["csrf_digest"], digest(cookie)):
            raise error(403, "CSRF_INVALID", "CSRF token is invalid")

    WriteSession = Annotated[None, Depends(require_csrf)]

    def identify_key(authorization: str | None) -> int:
        if not authorization or not authorization.startswith("Bearer "):
            raise error(401, "INVALID_API_KEY", "Valid Bearer API key required")
        token = authorization[7:]
        if not token.startswith("laya_") or len(token) < 32:
            raise error(401, "INVALID_API_KEY", "Valid Bearer API key required")
        with db.connect() as connection:
            row = connection.execute(
                "SELECT id FROM api_keys WHERE digest=? AND revoked_at IS NULL", (digest(token),)
            ).fetchone()
        if row is None:
            raise error(401, "INVALID_API_KEY", "Valid Bearer API key required")
        return row["id"]

    def api_key_id(authorization: Annotated[str | None, Header()] = None) -> int:
        return identify_key(authorization)

    ApiKeyId = Annotated[int, Depends(api_key_id)]

    def infer(payload: jev.JevRequest, source: str, key_id: int | None) -> dict[str, Any]:
        if engine is None:
            raise error(503, "MODEL_UNAVAILABLE", "Model is unavailable")
        started = time.monotonic()
        owner = jev.question_cache_owner.set(key_id)
        try:
            result = jev.predict(payload, engine)
            if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
                raise ValueError("Laya returned invalid answers")
            usage = result["usage"]
            if not isinstance(usage["input_tokens"], int) or not isinstance(usage["output_tokens"], int):
                raise ValueError("Laya returned invalid usage")
            if usage["input_tokens"] < 0 or usage["output_tokens"] < 0:
                raise ValueError("Laya returned negative usage")
            if result.get("model") != payload.model:
                raise ValueError("Laya returned invalid model")
        except HTTPException:
            raise
        except jev.ModelMismatch as exc:
            raise error(422, "MODEL_MISMATCH", str(exc)) from exc
        except jev.TokenLimit as exc:
            raise error(400, "max_tokens_exceeded", str(exc)) from exc
        except jev.InvalidContent as exc:
            raise error(400, "invalid_request", str(exc)) from exc
        except Exception as exc:
            logger.error("Laya inference failed: %s", type(exc).__name__, exc_info=True)
            raise error(503, "MODEL_UNAVAILABLE", "Model is unavailable")
        finally:
            jev.question_cache_owner.reset(owner)
        duration_ms = round((time.monotonic() - started) * 1000)
        usage_writer.submit(UsageEvent(
            utc_now(), source, key_id, result["model"],
            usage["input_tokens"], usage["output_tokens"], duration_ms,
        ))
        return result

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready() -> dict[str, str]:
        if engine is None:
            raise error(503, "MODEL_UNAVAILABLE", "Model files are missing")
        return {"status": "ready"}

    @app.post("/internal/auth/login")
    def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, str]:
        source = request.client.host if request.client else "unknown"
        since = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat(timespec="seconds")
        with db.connect() as connection:
            connection.execute("DELETE FROM login_attempts WHERE attempted_at<?", (since,))
            attempts = connection.execute(
                "SELECT COUNT(*) FROM login_attempts WHERE source=? AND username=?",
                (source, payload.username),
            ).fetchone()[0]
            if attempts >= 5:
                raise error(429, "LOGIN_RATE_LIMITED", "Too many login attempts. Try again later")
            connection.execute("INSERT INTO login_attempts VALUES (?,?,?)", (source, payload.username, utc_now()))
        try:
            valid_password = hasher.verify(settings.admin_password_hash, payload.password)
        except VerificationError:
            valid_password = False
        if payload.username != settings.admin_username or not valid_password:
            raise error(401, "INVALID_CREDENTIALS", "Invalid username or password")
        with db.connect() as connection:
            connection.execute("DELETE FROM login_attempts WHERE source=? AND username=?", (source, payload.username))
        session = secrets.token_urlsafe(48)
        csrf = secrets.token_urlsafe(32)
        expires = (datetime.now(timezone.utc) + timedelta(hours=settings.session_hours)).isoformat(timespec="seconds")
        with db.connect() as connection:
            connection.execute("INSERT INTO sessions VALUES (?,?,?)", (digest(session), digest(csrf), expires))
        is_https = request.url.scheme == "https" or request.headers.get("origin", "").startswith("https://")
        cookie_options = {"secure": is_https, "samesite": "lax", "path": "/", "max_age": settings.session_hours * 3600}
        response.set_cookie(SESSION_COOKIE, session, httponly=True, **cookie_options)
        response.set_cookie(CSRF_COOKIE, csrf, httponly=False, **cookie_options)
        return {"username": settings.admin_username}

    @app.get("/internal/auth/session")
    def session(request: Request, session: Session) -> dict[str, str]:
        return {"username": settings.admin_username, "csrf_token": request.cookies.get(CSRF_COOKIE, "")}

    @app.post("/internal/auth/logout")
    def logout(request: Request, response: Response, session: Session, _: WriteSession) -> dict[str, bool]:
        with db.connect() as connection:
            connection.execute("DELETE FROM sessions WHERE digest=?", (digest(session),))
        response.delete_cookie(SESSION_COOKIE, path="/")
        response.delete_cookie(CSRF_COOKIE, path="/")
        return {"ok": True}

    @app.get("/internal/api-keys")
    def list_keys(session: Session) -> list[dict[str, Any]]:
        with db.connect() as connection:
            rows = connection.execute(
                "SELECT id,name,mask,created_at,revoked_at,last_used_at FROM api_keys ORDER BY id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    @app.get("/internal/models")
    def available_models(session: Session) -> dict[str, list[str]]:
        return {"models": [jev.engine_model_id(engine)] if engine is not None else []}

    @app.post("/internal/api-keys", status_code=201)
    def create_key(payload: CreateKeyRequest, session: Session, _: WriteSession) -> dict[str, Any]:
        token = "laya_" + secrets.token_urlsafe(32)
        mask = "laya_••••" + token[-6:]
        with db.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO api_keys (name,digest,mask,created_at) VALUES (?,?,?,?)",
                (payload.name, digest(token), mask, utc_now()),
            )
        return {"id": cursor.lastrowid, "name": payload.name, "key": token, "mask": mask}

    @app.post("/internal/api-keys/{key_id}/revoke")
    def revoke_key(key_id: int, session: Session, _: WriteSession) -> dict[str, bool]:
        with db.connect() as connection:
            cursor = connection.execute(
                "UPDATE api_keys SET revoked_at=? WHERE id=? AND revoked_at IS NULL",
                (utc_now(), key_id),
            )
        if cursor.rowcount == 0:
            raise error(404, "KEY_NOT_FOUND", "Active API key not found")
        return {"ok": True}

    @app.get("/v1/models")
    def decision_models(key_id: ApiKeyId) -> dict[str, list[dict[str, str]]]:
        if engine is None:
            return {"models": []}
        model_id = jev.engine_model_id(engine)
        return {"models": [{
            "name": model_id,
            "description": "Laya AD v3 for text decisions with 8192-token context support.",
            "release_date": RELEASE_DATES[model_id],
        }]}

    @app.post("/v1/systemone")
    def systemone(key_id: ApiKeyId, payload: jev.JevRequest) -> dict[str, Any]:
        return infer(payload, "api_key", key_id)

    @app.post("/internal/playground")
    def playground(payload: jev.JevRequest, session: Session, _: WriteSession) -> dict[str, Any]:
        return infer(payload, "playground", None)

    @app.get("/internal/usage")
    def usage(session: Session) -> dict[str, Any]:
        with db.connect() as connection:
            totals = connection.execute(
                "SELECT COUNT(*) requests, COALESCE(SUM(input_tokens),0) input_tokens, COALESCE(SUM(output_tokens),0) output_tokens FROM usage_events"
            ).fetchone()
            daily = connection.execute(
                "SELECT substr(created_at,1,10) day, COUNT(*) requests, SUM(input_tokens) input_tokens, SUM(output_tokens) output_tokens FROM usage_events GROUP BY day ORDER BY day"
            ).fetchall()
            sources = connection.execute(
                "SELECT source, key_id, COUNT(*) requests, SUM(input_tokens) input_tokens, SUM(output_tokens) output_tokens FROM usage_events GROUP BY source,key_id ORDER BY requests DESC"
            ).fetchall()
        return {"totals": dict(totals), "daily": [dict(row) for row in daily], "sources": [dict(row) for row in sources]}

    if settings.frontend_dir.is_dir():
        app.frontend("/", directory=str(settings.frontend_dir))
    return app


# uvicorn 经 server.main:app 引用；pytest 导入本模块时跳过（测试自建 Settings + create_app）
if "pytest" not in sys.modules:
    app = create_app()
