"""
zebraid/api/routes/health.py
Health Check & Telemetry Endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from zebraid.api.deps import BiometricEngine, get_engine
from zebraid.config import settings
from zebraid.schemas.api import HealthResponse

router = APIRouter(tags=["System & Telemetry"])


@router.get("/health", response_model=HealthResponse, summary="System Health & Status")
@router.get("/healthz", response_model=HealthResponse, summary="Health Probe (Kubernetes & Render)", include_in_schema=False)
async def health_check(engine: BiometricEngine = Depends(get_engine)) -> HealthResponse:
    """
    Returns real-time system status, device hardware acceleration,
    model loading status, and registry statistics.
    """
    reg_size = len(engine.registry) if engine.registry else 0
    return HealthResponse(
        status="ok",
        service="ZebraID Coordinator",
        version="1.0.0",
        device=str(engine.device),
        model_loaded=engine.model is not None,
        embedding_dim=512,
        detector_loaded=engine.detector is not None,
        species_clf_loaded=engine.species_classifier is not None,
        zhash_fitted=engine.zhash_encoder is not None,
        faiss_loaded=True,
        registry_size=reg_size,
        confirm_threshold=settings.confirm_threshold,
        review_threshold=settings.review_threshold,
    )
