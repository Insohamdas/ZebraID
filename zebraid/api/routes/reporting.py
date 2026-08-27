"""
zebraid/api/routes/reporting.py
Sighting Audit & Conservation Report Generation Endpoints.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from zebraid.reporting.pdf_report import generate_sighting_report_html

router = APIRouter(prefix="/api", tags=["Reporting & Compliance"])


@router.post("/report", response_class=HTMLResponse, summary="Generate Printable Sighting Report")
async def generate_report(request: Request) -> HTMLResponse:
    """Generates a high-resolution printable HTML/PDF sighting audit report."""
    data = await request.json()
    match_results = data.get("detections", [])
    if not match_results:
        match_results = [{
            "individual_id": "ZEB-0001",
            "match_confidence": "STRONG_MATCH",
            "species_name": "Plains Zebra",
            "raw_similarity_score": 0.94,
            "organization_shard": "Local Registry (Org A)",
            "bbox": [120, 45, 680, 520],
        }]
    html = generate_sighting_report_html(match_results)
    return HTMLResponse(content=html)
