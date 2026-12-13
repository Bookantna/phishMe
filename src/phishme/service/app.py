from __future__ import annotations

import hmac
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response
except ImportError:  # pragma: no cover - optional serve extra
    FastAPI = None  # type: ignore[assignment,misc]
    Request = Any  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment,misc]
    Response = None  # type: ignore[assignment,misc]

from phishme.dom_card import DistilledDomCard
from phishme.rag import EvidenceStore
from phishme.slm import (
    CalibrationConfig,
    SlmBackend,
    VerdictThresholds,
    score_and_explain,
)

LOOPBACK_HOSTS = frozenset({"127.0.0.1"})
SUPPORTED_MODES = ("rag_ft", "closed_book_ft", "base_rag")
_CHROME_EXTENSION_ORIGIN_RE = re.compile(r"^chrome-extension://[a-p]{32}$")
_MAX_REQUEST_BYTES = 64 * 1024


def validate_loopback_host(host: str) -> str:
    """Enforce that the local service binds exclusively to 127.0.0.1."""
    cleaned = str(host or "").strip().lower()
    if cleaned not in LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing non-loopback bind host {host!r}; must bind exclusively to 127.0.0.1"
        )
    return cleaned


@dataclass
class DetectorRegistry:
    """In-process holder for the read-only Evidence Store and SLM backend (Linear Baseline stays in-browser)."""

    store: EvidenceStore
    slm_backend: SlmBackend
    calibrations: Mapping[str, CalibrationConfig] | None = None
    thresholds: Mapping[str, VerdictThresholds] | None = None

    def available_modes(self) -> tuple[str, ...]:
        return SUPPORTED_MODES

    def analyze(self, card: DistilledDomCard, *, mode: str = "rag_ft") -> dict[str, Any]:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"unsupported detector mode: {mode!r}")

        calibration = (self.calibrations or {}).get(mode, CalibrationConfig())
        thresholds = (self.thresholds or {}).get(mode, VerdictThresholds())

        if mode == "closed_book_ft":
            verdict = score_and_explain(
                card,
                evidence=None,
                backend=self.slm_backend,
                adapter_name="closed_book",
                detector_mode="closed_book_ft",
                calibration=calibration,
                thresholds=thresholds,
            )
            return {"verdict": verdict.to_dict(), "evidence": None}

        evidence = self.store.retrieve(card, allowed_splits=("train",))
        adapter_name = "rag" if mode == "rag_ft" else "base"
        verdict = score_and_explain(
            card,
            evidence=evidence,
            backend=self.slm_backend,
            adapter_name=adapter_name,
            detector_mode=mode,
            calibration=calibration,
            thresholds=thresholds,
        )
        return {"verdict": verdict.to_dict(), "evidence": evidence.to_dict()}


def create_app(
    registry: DetectorRegistry,
    *,
    bearer_token: str,
    allowed_origins: Sequence[str] = (),
) -> Any:
    """Create a hardened 127.0.0.1 FastAPI app with bearer-token auth and strict Origin allowlisting."""
    if FastAPI is None or JSONResponse is None or Response is None:  # pragma: no cover
        raise RuntimeError("optional dependency 'fastapi' is required; install phishme[serve]")

    token = str(bearer_token or "").strip()
    if len(token) < 16:
        raise ValueError("bearer_token must be at least 16 characters long")

    allowed_set = frozenset(str(origin).strip() for origin in allowed_origins if str(origin).strip())
    for origin in allowed_set:
        if not _CHROME_EXTENSION_ORIGIN_RE.match(origin):
            raise ValueError(
                f"allowed_origins entries must be exact chrome-extension://<32-char-id> origins, got {origin!r}"
            )

    app = FastAPI(title="phishMe Local V4 Service", docs_url=None, redoc_url=None, openapi_url=None)
    brand_count = len(registry.store.brand_registry.profiles)

    def _origin_decision(request: Request) -> tuple[bool, str | None]:
        origin = request.headers.get("origin")
        if not origin:
            return True, None
        # Reject ALL browser Origin headers unless explicitly allowlisted
        return (origin in allowed_set), origin

    def _cors_headers(origin: str | None) -> dict[str, str]:
        if not origin:
            return {}
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Authorization, Content-Type",
            "Vary": "Origin",
        }

    def _check_bearer(request: Request) -> bool:
        auth = request.headers.get("authorization") or ""
        prefix = "Bearer "
        if not auth.startswith(prefix):
            return False
        provided = auth[len(prefix) :].strip()
        return hmac.compare_digest(provided, token)

    @app.options("/v1/analyze")
    @app.options("/health")
    async def preflight(request: Request) -> Response:
        ok, origin = _origin_decision(request)
        if not ok:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return Response(status_code=204, headers=_cors_headers(origin))

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        ok, origin = _origin_decision(request)
        if not ok:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return JSONResponse(
            {
                "status": "ok",
                "model_id": registry.slm_backend.model_id,
                "modes": list(registry.available_modes()),
                "evidence_store_rows": registry.store.manifest.get("row_count", 0),
                "brand_count": brand_count,
            },
            headers=_cors_headers(origin),
        )

    @app.post("/v1/analyze")
    async def analyze(request: Request) -> JSONResponse:
        ok, origin = _origin_decision(request)
        if not ok:
            return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        if not _check_bearer(request):
            return JSONResponse({"detail": "unauthorized"}, status_code=401, headers=_cors_headers(origin))

        raw_body = await request.body()
        if len(raw_body) > _MAX_REQUEST_BYTES:
            return JSONResponse({"detail": "payload too large"}, status_code=413, headers=_cors_headers(origin))

        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse({"detail": "invalid JSON body"}, status_code=400, headers=_cors_headers(origin))

        if not isinstance(payload, Mapping):
            return JSONResponse({"detail": "JSON root must be an object"}, status_code=400, headers=_cors_headers(origin))

        mode = str(payload.get("mode") or "rag_ft").strip()
        raw_card = payload.get("dom_card")
        if not isinstance(raw_card, Mapping):
            return JSONResponse({"detail": "dom_card must be a mapping"}, status_code=400, headers=_cors_headers(origin))
        try:
            card = DistilledDomCard.from_dict(raw_card)
            result = registry.analyze(card, mode=mode)
        except (TypeError, ValueError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400, headers=_cors_headers(origin))
        except RuntimeError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=503, headers=_cors_headers(origin))

        return JSONResponse(result, status_code=200, headers=_cors_headers(origin))

    return app
