"""
zebraid/schemas/api.py
Strict Pydantic V2 Schemas for ZebraID API endpoints.
"""

from __future__ import annotations

from typing import Any, List, Optional
from pydantic import BaseModel, Field


class AuditStep(BaseModel):
    step: str = Field(..., description="Name of the processing step")
    duration_ms: float = Field(..., description="Duration in milliseconds")
    status: str = Field(default="COMPLETE", description="Status code (COMPLETE/REJECTED/FAILED)")


class PipelineAudit(BaseModel):
    total_pipeline_ms: float = Field(..., description="Total pipeline latency in ms")
    bytes_sent_to_org_b: int = Field(default=0, description="Payload bytes transmitted to remote nodes")
    raw_image_sent_to_org_b: bool = Field(default=False, description="Whether raw image was transmitted")
    gps_sent_to_org_b: bool = Field(default=False, description="Whether GPS telemetry was transmitted")
    processing_steps: List[AuditStep] = Field(default_factory=list, description="Step breakdown")


class DetectionResult(BaseModel):
    detection_id: int = Field(..., description="Index of detection in image")
    bbox: List[int] = Field(..., description="Bounding box [x1, y1, x2, y2]")
    detection_confidence: float = Field(..., description="Detector confidence score")
    species_name: str = Field(..., description="Plains Zebra or Grevy's Zebra")
    species_code: str = Field(..., description="equus_quagga or equus_grevyi")
    stripe_density: str = Field(default="medium", description="Stripe density metric")
    individual_id: str = Field(..., description="Assigned or matched Zebra ID (e.g. ZEB-0001)")
    is_new: bool = Field(default=False, description="Whether this is a newly enrolled individual")
    needs_review: bool = Field(default=False, description="Whether human review is required")
    match_status: str = Field(..., description="CONFIRMED / NEEDS_REVIEW / NEW_REGISTRATION")
    match_confidence: str = Field(..., description="HIGH / MEDIUM / LOW")
    raw_similarity_score: float = Field(..., description="Hamming similarity percentage (0.0 - 1.0)")
    hamming_distance: int = Field(..., description="Number of differing bits (0 - 256)")
    organization_shard: str = Field(default="Local Registry (Org A)", description="Originating shard")
    observation_count: int = Field(default=1, description="Total recorded sightings")
    crop_b64: Optional[str] = Field(default=None, description="Base64 encoded JPEG of cropped zebra")
    reference_image_b64: Optional[str] = Field(default=None, description="Base64 encoded reference image")
    heatmap_b64: Optional[str] = Field(default=None, description="Base64 encoded attention heatmap overlay")
    z_hash_hex: Optional[str] = Field(default=None, description="256-bit Z-Hash hex string (64 chars)")
    latency_ms: float = Field(default=0.0, description="FAISS query latency in ms")


class LocalMatchResult(BaseModel):
    org_url: str = Field(..., description="Local node URL")
    match_bucket: str = Field(..., description="CONFIRMED / NEEDS_REVIEW / NEW_INDIVIDUAL / NO_ZEBRA_DETECTED")
    record_id: str = Field(..., description="Matched record ID")
    species: str = Field(..., description="Species classification")
    latency_ms: float = Field(default=0.0, description="Query latency in ms")
    query_id: str = Field(..., description="Unique query audit token")


class RemoteMatchResult(BaseModel):
    org_url: str = Field(..., description="Remote node URL")
    match_bucket: str = Field(..., description="Remote match bucket")
    record_id: Optional[str] = Field(default=None, description="Remote matched record ID")
    species: Optional[str] = Field(default=None, description="Remote species")
    similarity_score: Optional[float] = Field(default=None, description="Remote similarity score")
    hamming_distance: Optional[int] = Field(default=None, description="Remote hamming distance")
    latency_ms: float = Field(default=0.0, description="Cross-node round-trip latency in ms")
    status: str = Field(default="ok", description="Status of remote query")


class IdentificationResponse(BaseModel):
    status: Optional[str] = Field(default=None, description="no_detection / non_zebra_detected / success")
    message: Optional[str] = Field(default=None, description="Informative status message")
    pipeline: dict = Field(default_factory=dict, description="Pipeline configuration metadata")
    detections: List[DetectionResult] = Field(default_factory=list, description="List of zebra detections")
    local_match: LocalMatchResult = Field(..., description="Local match results")
    remote_match: Optional[RemoteMatchResult] = Field(default=None, description="Optional remote shard result")
    audit: PipelineAudit = Field(..., description="Complete privacy and pipeline audit trail")


class ReviewDecisionRequest(BaseModel):
    action: str = Field(..., description="'confirm' to link match, or 'register_new' to register new ID")
    candidate_id: Optional[str] = Field(default=None, description="Target candidate Zebra ID")
    zebra_id: Optional[str] = Field(default=None, description="Target candidate Zebra ID alias")
    z_hash_hex: Optional[str] = Field(default=None, description="Z-Hash hex string")
    species: Optional[str] = Field(default="Plains Zebra", description="Species name")
    image_path: Optional[str] = Field(default="", description="Path to sighting crop")
    similarity_score: Optional[float] = Field(default=0.70, description="Similarity score")
    bbox: Optional[List[int]] = Field(default=None, description="Bounding box")


class ReviewDecisionResponse(BaseModel):
    status: str = Field(default="ok", description="Status code (ok / success)")
    action_taken: str = Field(..., description="confirm / register_new")
    assigned_id: str = Field(..., description="Assigned Zebra ID")
    zebra_id: str = Field(..., description="Assigned Zebra ID alias")
    message: str = Field(..., description="User-facing status confirmation")


class HealthResponse(BaseModel):
    status: str = Field(default="ok", description="System health status")
    service: str = Field(default="ZebraID Coordinator", description="Service name")
    version: str = Field(default="1.0.0", description="API version")
    device: str = Field(..., description="Compute device (cpu/mps/cuda)")
    model_loaded: bool = Field(..., description="Whether MegaDescriptor ViT is active")
    embedding_dim: int = Field(default=512, description="Feature vector dimensionality")
    detector_loaded: bool = Field(..., description="Whether SSDLite Zebra Detector is active")
    species_clf_loaded: bool = Field(..., description="Whether Species Classifier is active")
    zhash_fitted: bool = Field(..., description="Whether Z-Hash encoder is active")
    faiss_loaded: bool = Field(default=True, description="Whether FAISS binary index is loaded")
    registry_size: int = Field(..., description="Total enrolled individuals in database")
    confirm_threshold: float = Field(..., description="Auto-confirm threshold")
    review_threshold: float = Field(..., description="Human review threshold")


class SightingSummary(BaseModel):
    sighting_id: int
    zebra_id: str
    individual_name: str
    species: str
    match_status: str
    match_confidence: float
    hamming_distance: int
    timestamp: str
    organization_shard: str


class SightingsHistoryResponse(BaseModel):
    total_sightings: int
    sightings: List[SightingSummary]


class RegistryResetResponse(BaseModel):
    status: str
    registry_size: int
    message: str
