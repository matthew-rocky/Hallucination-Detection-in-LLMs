"""FastAPI entry point for the full-stack hallucination detection dashboard."""

from __future__ import annotations

import json
import os
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from backend.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse, MethodInfo
from backend.services.detector_service import (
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
MAX_UPLOAD_FILE_BYTES = 2097152
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".docx"}

limiter = Limiter(key_func=get_remote_address, default_limits=["30/minute"])

app = FastAPI(
    title="Hallucination Detection Dashboard API",
    version="1.0.0",
    description="FastAPI wrapper around the existing local hallucination detector methods.",
)

app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://hallucination.matthewrocky.com",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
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


@app.post("/api/analyze", response_model=AnalyzeResponse)
@limiter.limit("10/minute")
def analyze(request: Request, payload: AnalyzeRequest) -> AnalyzeResponse:
    """Run selected detector methods."""
    text_length = sum(
        len(value)
        for value in (
            payload.question,
            payload.answer,
            payload.source_text,
            payload.evidence_text,
            payload.sampled_answers_text,
        )
    )
    if text_length > MAX_ANALYZE_TEXT_LENGTH:
        raise HTTPException(
            status_code=413,
            detail=f"Combined input text exceeds the {MAX_ANALYZE_TEXT_LENGTH} character limit.",
        )
    selected = normalize_selected_methods(payload.mode, payload.selected_methods)
    run_payload = (
        payload.model_dump(exclude={"mode", "selected_methods"})
        if hasattr(payload, "model_dump")
        else payload.dict(exclude={"mode", "selected_methods"})
    )
    results, warnings = run_analysis(
        mode=payload.mode,
        selected_methods=selected,
        payload=run_payload,
    )
    return AnalyzeResponse(
        ok=not warnings,
        mode=payload.mode,
        selected_methods=selected,
        results=results,
        summary=summarize_results(results),
        warnings=warnings,
    )


@app.post("/api/upload-analyze", response_model=AnalyzeResponse)
@limiter.limit("5/minute")
async def upload_analyze(
    request: Request,
    mode: Annotated[str, Form()] = "quick",
    selected_methods: Annotated[str, Form()] = "[]",
    question: Annotated[str, Form()] = "",
    answer: Annotated[str, Form()] = "",
    source_text: Annotated[str, Form()] = "",
    evidence_text: Annotated[str, Form()] = "",
    sampled_answers_text: Annotated[str, Form()] = "",
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> AnalyzeResponse:
    """Run analysis with uploaded local evidence documents."""
    for upload in files or []:
        extension = os.path.splitext(upload.filename or "")[1].lower()
        if extension not in ALLOWED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{extension or 'unknown'}'. Allowed extensions: .pdf, .txt, .docx.",
            )
        if upload.size is not None and upload.size > MAX_UPLOAD_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{upload.filename} exceeds the 2 MB upload size limit.",
            )
    try:
        parsed_methods = json.loads(selected_methods)
        if not isinstance(parsed_methods, list):
            parsed_methods = []
    except json.JSONDecodeError:
        parsed_methods = []
    resolved_mode = "compare" if mode == "compare" else "quick"
    selected = normalize_selected_methods(resolved_mode, [str(item) for item in parsed_methods])
    documents, upload_warnings = await load_upload_documents(files)
    results, validation_warnings = run_analysis(
        mode=resolved_mode,
        selected_methods=selected,
        payload={
            "question": question,
            "answer": answer,
            "source_text": source_text,
            "evidence_text": evidence_text,
            "sampled_answers_text": sampled_answers_text,
        },
        uploaded_documents=documents,
    )
    return AnalyzeResponse(
        ok=not validation_warnings,
        mode=resolved_mode,
        selected_methods=selected,
        results=results,
        summary=summarize_results(results),
        warnings=upload_warnings + validation_warnings,
    )
