"""
zebraid/api/routes/__init__.py
Sub-routers for ZebraID API.
"""

from zebraid.api.routes.health import router as health_router
from zebraid.api.routes.identification import router as identification_router
from zebraid.api.routes.registry import router as registry_router
from zebraid.api.routes.reporting import router as reporting_router
from zebraid.api.routes.review import router as review_router

__all__ = [
    "health_router",
    "identification_router",
    "review_router",
    "registry_router",
    "reporting_router",
]
