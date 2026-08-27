"""
zebraid/api/routes/review.py
Human-in-the-Loop Review Resolution Endpoints.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from zebraid.api.deps import BiometricEngine, get_engine
from zebraid.schemas.api import ReviewDecisionRequest, ReviewDecisionResponse

logger = logging.getLogger("zebraid.review")
router = APIRouter(prefix="/api/review", tags=["Human Biologist Review"])


@router.post("/decision", response_model=ReviewDecisionResponse, summary="Submit Biologist Review Decision")
async def resolve_review_decision(
    req: ReviewDecisionRequest,
    engine: BiometricEngine = Depends(get_engine),
) -> ReviewDecisionResponse:
    """
    Resolves human-in-the-loop inspection for ambiguous sightings (58% - 74% similarity):
      - 'confirm': Links the sighting audit to the existing candidate ID.
      - 'register_new': Enrolls the sighting as a brand new individual.
    """
    if not engine.registry:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Registry database is unavailable",
        )

    if req.action == "confirm":
        rec = engine.registry.confirm_review_match(
            zebra_id=req.candidate_id,
            similarity_score=0.70,
            image_path=req.image_path,
            bbox=req.bbox,
        )
        logger.info(f"Biologist confirmed sighting match for {req.candidate_id}")
        return ReviewDecisionResponse(
            status="success",
            action_taken="confirm",
            assigned_id=req.candidate_id,
            message=f"Verified and linked sighting to {req.candidate_id}.",
        )

    elif req.action == "register_new":
        if not req.z_hash_hex:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing z_hash_hex for new registration",
            )
        z_hash = bytes.fromhex(req.z_hash_hex)
        new_id = engine.registry.enroll(
            z_hash=z_hash,
            species=req.species or "Plains Zebra",
            reference_image_path=req.image_path,
            extra={"bbox": req.bbox},
        )
        logger.info(f"Biologist enrolled new individual: {new_id}")
        return ReviewDecisionResponse(
            status="success",
            action_taken="register_new",
            assigned_id=new_id,
            message=f"Successfully enrolled new individual {new_id} in registry.",
        )

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Invalid review action: {req.action}",
    )
