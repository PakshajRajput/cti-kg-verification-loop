"""Lightweight Vercel gateway for the CTI pipeline.

The ML/RAG worker runs separately. Set CTI_BACKEND_URL to its public base URL.
"""
from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

BACKEND_URL = os.getenv("CTI_BACKEND_URL", "").rstrip("/")
TIMEOUT = float(os.getenv("CTI_BACKEND_TIMEOUT", "90"))

app = FastAPI(
    title="CTI Knowledge Graph Pipeline",
    description="Vercel gateway for the separately hosted CTI extraction and verification worker.",
    version="0.2.0",
)


async def _forward(path: str, request: Request) -> JSONResponse:
    if not BACKEND_URL:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "backend_not_configured",
                "message": "Set CTI_BACKEND_URL to the deployed full-pipeline worker. "
                           "The ML/RAG pipeline is intentionally not bundled in Vercel.",
            },
        )
    try:
        payload: Any = await request.json()
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            response = await client.post(f"{BACKEND_URL}{path}", json=payload)
        try:
            body = response.json()
        except ValueError:
            body = {"detail": response.text}
        return JSONResponse(status_code=response.status_code, content=body)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="CTI worker timed out.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach CTI worker: {exc}") from exc


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "name": "CTI Knowledge Graph Pipeline",
        "status": "gateway_online",
        "backend_configured": bool(BACKEND_URL),
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    if not BACKEND_URL:
        return {
            "status": "gateway_online",
            "pipeline_status": "backend_not_configured",
            "backend_configured": False,
        }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{BACKEND_URL}/health")
        return {
            "status": "gateway_online",
            "pipeline_status": "reachable" if response.is_success else "worker_unhealthy",
            "backend_configured": True,
            "worker_status_code": response.status_code,
            "worker": response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text,
        }
    except httpx.HTTPError as exc:
        return {
            "status": "gateway_online",
            "pipeline_status": "worker_unreachable",
            "backend_configured": True,
            "error": str(exc),
        }


@app.post("/extract")
async def extract(request: Request) -> JSONResponse:
    return await _forward("/extract", request)


@app.post("/extract/baseline")
async def extract_baseline(request: Request) -> JSONResponse:
    return await _forward("/extract/baseline", request)


@app.get("/graph/stats")
async def graph_stats() -> JSONResponse:
    if not BACKEND_URL:
        raise HTTPException(status_code=503, detail="CTI_BACKEND_URL is not configured.")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            response = await client.get(f"{BACKEND_URL}/graph/stats")
        try:
            body = response.json()
        except ValueError:
            body = {"detail": response.text}
        return JSONResponse(status_code=response.status_code, content=body)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach CTI worker: {exc}") from exc
