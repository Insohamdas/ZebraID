"""
zebraid/api/routes/registry.py
Biometric Registry & Database Administration Endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status

from zebraid.api.deps import BiometricEngine, get_engine
from zebraid.schemas.api import RegistryResetResponse

logger = logging.getLogger("zebraid.registry")
router = APIRouter(prefix="/api/registry", tags=["Registry Administration"])


@router.get("/zebras", summary="List Enrolled Zebras")
async def list_enrolled_zebras(
    engine: BiometricEngine = Depends(get_engine),
) -> List[Dict[str, Any]]:
    """Lists all currently enrolled individuals in the biometric database."""
    if not engine.registry:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Registry unavailable",
        )
    return engine.registry.get_all_zebras()


@router.post("/reset", response_model=RegistryResetResponse, summary="Reset Registry Database")
async def reset_registry(
    engine: BiometricEngine = Depends(get_engine),
) -> RegistryResetResponse:
    """Administrative reset: purges all sightings, mappings, and vector indices."""
    if engine.registry:
        engine.registry.reset_database()
        logger.info("Registry database and FAISS index reset to 0 records")
    return RegistryResetResponse(
        status="ok",
        registry_size=0,
        message="Registry database and vector index reset successfully.",
    )
