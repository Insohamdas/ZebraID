"""
zebraid/api/router.py
Master API Router aggregating all domain sub-routers.
"""

from __future__ import annotations

from fastapi import APIRouter

from zebraid.api.routes.health import router as health_router
from zebraid.api.routes.identification import router as identification_router
from zebraid.api.routes.registry import router as registry_router
from zebraid.api.routes.reporting import router as reporting_router
from zebraid.api.routes.review import router as review_router

api_router = APIRouter()

# Include sub-routers
api_router.include_router(health_router)
api_router.include_router(identification_router)
api_router.include_router(review_router)
api_router.include_router(registry_router)
api_router.include_router(reporting_router)
