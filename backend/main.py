"""FastAPI entry point for the full-stack hallucination detection dashboard."""

from __future__ import annotations

import json
import os
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse, MethodInfo
from detectors.signal.features import parse_sampled_answers
from methods.sep_check import METHOD_NAME as SEP_METHOD
from backend.services.detector_service import (
    DOC_METHODS,
    UploadTooLargeError,
    get_field_specs,
    get_methods,
    get_sample_pairs,
    get_samples,
    load_upload_documents,
    normalize_selected_methods,
    run_analysis,
    summarize_results,
)


MAX_ANALYZE_TEXT_LENGTH = 8000
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_FILE_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_CHARS = 100_000
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".md", ".json", ".jsonl"}
# Allow space for escaped Unicode, field names and multipart boundaries.
MAX_REQUEST_OVERHEAD = 128 * 1024


class AnalysisBodyLimit:
    """Limit request bodies before the framework buffers JSON or spools uploads."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        budget = MAX_REQUEST_OVERHEAD
        if scope["path"].rstrip("/") == "/api/upload-analyze":
            budget += MAX_UPLOAD_TOTAL_BYTES
        try:
            length = int(Headers(scope=scope).get("content-length", "0"))
        except ValueError:
            length = -1
        if length < 0 or length > budget:
            status = 400 if length < 0 else 413
            response = JSONResponse({"detail": "Invalid or excessive request size."}, status_code=status)
            return await response(scope, receive, send)

        async def limited_receive() -> Message:
            nonlocal budget
            message = await receive()
            budget -= len(message.get("body", b""))
            if budget < 0:
                raise HTTPException(status_code=413, detail="Request body too large.")
            return message

        await self.app(scope, limited_receive, send)

limiter = Limiter(key_func=get_remote_address, default_limits=["30/minute"])

app = FastAPI(
    title="Hallucination Detection Dashboard API",
    version="1.0.0",
    description="FastAPI wrapper around the existing local hallucination detector methods.",
)

app.state.limiter = limiter
app.add_middleware(AnalysisBodyLimit)
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://hallucination.matthewrocky.com",
        "https://hallucination-detection-in-ll-ms.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return a JSON 429 response when a client exceeds its rate limit."""
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded: {exc.detail}. Please slow down and try again shortly."},
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return backend health and method count."""
    return HealthResponse(method_count=len(get_methods()), sample_count=len(get_samples()))


@app.get("/api/methods", response_model=list[MethodInfo])
def methods() -> list[dict]:
    """Return detector method metadata used by the frontend."""
    return get_methods()


@app.get("/api/fields")
def fields() -> dict:
    """Return input field metadata."""
    return get_field_specs()


@app.get("/api/samples")
def samples() -> list[dict]:
    """Return curated sample cases."""
    return get_samples()


@app.get("/api/sample-pairs")
def sample_pairs() -> dict:
    """Return low/high sample pairs for every detector method."""
    return get_sample_pairs()


def _validate_request(payload: AnalyzeRequest) -> None:
    fields = payload.model_dump(exclude={"mode", "selected_methods"})
    if sum(map(len, fields.values())) > MAX_ANALYZE_TEXT_LENGTH:
        raise HTTPException(
            status_code=413,
            detail=f"Combined input text exceeds the {MAX_ANALYZE_TEXT_LENGTH} character limit.",
        )
    try:
        payload.selected_methods = normalize_selected_methods(payload.mode, payload.selected_methods)
        if SEP_METHOD in payload.selected_methods:
            parse_sampled_answers(payload.sampled_answers_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _execute(payload: AnalyzeRequest, documents: list | None = None) -> AnalyzeResponse:
    results, warnings = run_analysis(
        mode=payload.mode,
        selected_methods=payload.selected_methods,
        payload=payload.model_dump(exclude={"mode", "selected_methods"}),
        uploaded_documents=documents,
    )
    return AnalyzeResponse(
        ok=any(result["available"] for result in results),
        mode=payload.mode,
        selected_methods=payload.selected_methods,
        results=results,
        summary=summarize_results(results),
        warnings=warnings,
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
@limiter.limit("10/minute")
def analyze(request: Request, payload: AnalyzeRequest) -> AnalyzeResponse:
    """Run selected detector methods."""
    _validate_request(payload)
    return _execute(payload)


@app.post("/api/upload-analyze", response_model=AnalyzeResponse)
@limiter.limit("5/minute")
async def upload_analyze(
    request: Request,
    mode: Annotated[Literal["quick", "compare"], Form()] = "quick",
    selected_methods: Annotated[str, Form()] = "[]",
    question: Annotated[str, Form()] = "",
    answer: Annotated[str, Form()] = "",
    source_text: Annotated[str, Form()] = "",
    evidence_text: Annotated[str, Form()] = "",
    sampled_answers_text: Annotated[str, Form()] = "",
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> AnalyzeResponse:
    """Run analysis with uploaded local evidence documents."""
    if len(files or []) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_FILES} files.")
    try:
        parsed_methods = json.loads(selected_methods)
        if not isinstance(parsed_methods, list) or any(not isinstance(m, str) for m in parsed_methods):
            raise ValueError
    except (ValueError, RecursionError) as exc:
        raise HTTPException(status_code=422, detail="Expected a JSON list of detector names.") from exc
    payload = AnalyzeRequest(
        mode=mode,
        selected_methods=parsed_methods,
        question=question,
        answer=answer,
        source_text=source_text,
        evidence_text=evidence_text,
        sampled_answers_text=sampled_answers_text,
    )
    _validate_request(payload)
    if files and DOC_METHODS.isdisjoint(payload.selected_methods):
        raise HTTPException(status_code=422, detail="The selected detectors do not accept file uploads.")
    for upload in files or []:
        extension = os.path.splitext(upload.filename or "")[1].lower()
        if extension not in ALLOWED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Allowed extensions: " + ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS)),
            )
    try:
        documents = await load_upload_documents(
            files,
            max_bytes=MAX_UPLOAD_FILE_BYTES,
            max_total_bytes=MAX_UPLOAD_TOTAL_BYTES,
            max_chars=MAX_UPLOAD_CHARS,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await run_in_threadpool(_execute, payload, documents)
