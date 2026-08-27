"""
zebraid/api/routes/identification.py
Biometric Identification & Re-Identification Endpoints.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from PIL import Image

from zebraid.api.deps import BiometricEngine, get_engine
from zebraid.config import settings
from zebraid.schemas.api import IdentificationResponse

logger = logging.getLogger("zebraid.identification")
router = APIRouter(tags=["Biometric Identification"])


@router.post("/identify", summary="Identify Zebra from Image")
async def identify_zebra(
    file: UploadFile = File(..., description="Uploaded animal field photo"),
    query_org_b: bool = Form(default=False, description="Whether to query remote Org B shard"),
    engine: BiometricEngine = Depends(get_engine),
) -> Dict[str, Any]:
    """
    Executes the full biometric re-identification pipeline:
      1. Ingests raw photo & validates visual integrity.
      2. Object detection (SSDLite) to locate zebras.
      3. Species classifier validation (rejects non-zebra animals & documents).
      4. MegaDescriptor ViT 512-dim feature embedding.
      5. 256-bit Z-Hash PCA quantization.
      6. Persistent FAISS SQLite 3-tier registry matching.
      7. Optional Zero-Knowledge federated cross-organization matching.
    """
    t0 = time.perf_counter()

    # 1. Decode Image
    try:
        raw_bytes = await file.read()
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        logger.error(f"Image decode failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot decode image: {exc}",
        )

    image_size = pil_image.size
    t_ingest_ms = (time.perf_counter() - t0) * 1000

    # 2. Zebra Detection
    t_det_start = time.perf_counter()
    detections = engine.detector.detect_zebras(pil_image) if engine.detector else []
    t_det_ms = (time.perf_counter() - t_det_start) * 1000

    # Non-Zebra Rejection (0 proposals found)
    if not detections:
        return {
            "status": "no_detection",
            "message": "No zebra detected in the image. Please upload a clear photo of a zebra.",
            "pipeline": {
                "image_size": list(image_size),
                "num_detections": 0,
                "embedding_dim": 512,
                "z_hash_payload_bytes": 0,
                "zhash_note": "No zebra pattern detected",
            },
            "detections": [],
            "local_match": {
                "org_url": settings.org_a_url,
                "match_bucket": "NO_ZEBRA_DETECTED",
                "record_id": "NO_ZEBRA",
                "species": "Unknown",
                "latency_ms": round(t_det_ms, 2),
                "query_id": "QR-NONE-00000",
            },
            "audit": {
                "total_pipeline_ms": round((time.perf_counter() - t0) * 1000, 2),
                "bytes_sent_to_org_b": 0,
                "raw_image_sent_to_org_b": False,
                "gps_sent_to_org_b": False,
                "processing_steps": [
                    {"step": "Image Ingestion & Payload Audit", "duration_ms": round(t_ingest_ms, 2), "status": "COMPLETE"},
                    {"step": "YOLO Zebra Detection (0 Zebras Found)", "duration_ms": round(t_det_ms, 2), "status": "REJECTED"},
                ],
            },
        }

    # 3. Process Detections
    detection_results = []
    t_emb_ms = 0.0
    t_zhash_ms = 0.0
    t_faiss_ms = 0.0
    primary_zhash_bytes = 0

    for i, det in enumerate(detections):
        crop = det["crop"]
        bbox = det["bbox"]

        # Base64 crop preview
        crop_buf = io.BytesIO()
        crop.save(crop_buf, format="JPEG", quality=92)
        crop_b64 = f"data:image/jpeg;base64,{base64.b64encode(crop_buf.getvalue()).decode('utf-8')}"

        # Species Validation
        spec_info = engine.species_classifier.classify(crop) if engine.species_classifier else {"is_zebra": True, "species_name": "Plains Zebra", "species_code": "equus_quagga", "confidence": 0.95}

        # Rejection of Non-Zebra Animals
        if not spec_info.get("is_zebra", True):
            return {
                "status": "non_zebra_detected",
                "message": "No zebra detected in the image. Please upload a clear photo of a zebra.",
                "pipeline": {
                    "image_size": list(image_size),
                    "num_detections": 0,
                    "embedding_dim": 512,
                    "z_hash_payload_bytes": 0,
                    "zhash_note": "Suspended (No zebra detected)",
                },
                "detections": [],
                "local_match": {
                    "org_url": settings.org_a_url,
                    "match_bucket": "NO_ZEBRA_DETECTED",
                    "record_id": "REJECTED",
                    "species": "Unknown",
                    "latency_ms": round(t_det_ms, 2),
                    "query_id": "QR-NONE-00000",
                },
                "audit": {
                    "total_pipeline_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "bytes_sent_to_org_b": 0,
                    "raw_image_sent_to_org_b": False,
                    "gps_sent_to_org_b": False,
                    "processing_steps": [
                        {"step": "Image Ingestion & Payload Audit", "duration_ms": round(t_ingest_ms, 2), "status": "COMPLETE"},
                        {"step": "Species Filter: Non-Zebra Rejected", "duration_ms": round(t_det_ms, 2), "status": "REJECTED"},
                    ],
                },
            }

        # Attention Heatmap Overlay
        heatmap_b64 = engine.heatmap_generator.generate_heatmap_overlay(crop) if engine.heatmap_generator else None

        # 512-dim Embedding & 256-bit Z-Hash
        t_emb_start = time.perf_counter()
        emb = engine.run_inference(crop)
        t_emb_ms += (time.perf_counter() - t_emb_start) * 1000

        t_zh_start = time.perf_counter()
        crop_z_hash = engine.encode_zhash(emb)
        t_zhash_ms += (time.perf_counter() - t_zh_start) * 1000
        primary_zhash_bytes = len(crop_z_hash)

        # Persist crop asset
        settings.enrolled_dir.mkdir(parents=True, exist_ok=True)
        crop_file = settings.enrolled_dir / f"crop_{int(time.time()*1000)}_{i}.jpg"
        crop.save(crop_file, format="JPEG", quality=95)

        # 3-Tier Registry Match or Enroll
        t_faiss_start = time.perf_counter()
        match_info = engine.registry.match_or_enroll(
            z_hash=crop_z_hash,
            species=spec_info["species_name"],
            image_path=str(crop_file),
            bbox=bbox,
        )
        t_faiss_ms += (time.perf_counter() - t_faiss_start) * 1000

        matched_id = match_info["zebra_id"]
        is_new = match_info.get("is_new", False)
        match_status = match_info["match_status"]
        similarity_score = match_info["similarity_score"]
        latency_ms = match_info["query_time_ms"]
        query_id = f"QR-{matched_id}-{int(time.time()*1000)%100000:05d}"

        # Reference image preview
        ref_image_b64 = None
        zebra_rec = engine.registry.get_zebra(matched_id)
        if zebra_rec and zebra_rec.get("reference_image_path"):
            ref_path = Path(zebra_rec["reference_image_path"])
            if ref_path.exists():
                try:
                    ref_bytes = ref_path.read_bytes()
                    ref_image_b64 = f"data:image/jpeg;base64,{base64.b64encode(ref_bytes).decode('utf-8')}"
                except Exception:
                    ref_image_b64 = None

        # Cross-organization federated query (Org B)
        remote_result = None
        if query_org_b and engine.federation_client:
            try:
                fed_res = await engine.federation_client.query_async(settings.org_b_url, crop_z_hash)
                remote_result = fed_res
            except Exception as exc:
                logger.warning(f"Federated query to Org B failed: {exc}")

        # Geo Migration Analytics
        geo_data = engine.geo_tracker.generate_migration_analytics(matched_id, spec_info["species_name"]) if engine.geo_tracker else None

        shard_label = "Local Registry (Org A)"
        if query_org_b and remote_result:
            if remote_result.match_bucket != "NO_MATCH":
                shard_label = f"Org A + Remote Org B ({remote_result.match_bucket})"
            else:
                shard_label = "Local Registry (Org A) [Queried Org B: NO_MATCH]"

        detection_results.append({
            "detection_idx": i + 1,
            "bbox": bbox,
            "confidence": det["confidence"],
            "species_name": spec_info["species_name"],
            "species_code": spec_info["species_code"],
            "individual_id": matched_id,
            "is_new": is_new,
            "needs_review": match_info.get("needs_review", False),
            "match_status": match_status,
            "match_confidence": match_info["match_confidence"],
            "raw_similarity_score": round(float(similarity_score), 4),
            "hamming_distance": match_info.get("hamming_distance", 0),
            "metric_name": "Hamming Similarity (256-bit Z-Hash)",
            "observation_count": match_info.get("observation_count", 1),
            "organization_shard": shard_label,
            "z_hash_hex": crop_z_hash.hex(),
            "heatmap_b64": heatmap_b64,
            "crop_b64": crop_b64,
            "reference_image_b64": ref_image_b64,
            "geo_analytics": geo_data,
            "latency_ms": round(latency_ms, 2),
            "query_id": query_id,
        })

    total_ms = (time.perf_counter() - t0) * 1000
    primary = detection_results[0] if detection_results else {}

    processing_steps = [
        {"step": "Image Ingestion & Payload Audit", "duration_ms": round(t_ingest_ms, 2), "status": "COMPLETE"},
        {"step": "YOLO Zebra Detection & ROI Crop", "duration_ms": round(t_det_ms, 2), "status": "COMPLETE"},
        {"step": "MegaDescriptor-L-384 Vision Transformer Embedding", "duration_ms": round(t_emb_ms, 2), "status": "COMPLETE"},
        {"step": "256-bit Z-Hash PCA Quantization", "duration_ms": round(t_zhash_ms, 2), "status": "COMPLETE"},
        {"step": "Persistent FAISS Binary Hamming Index Query", "duration_ms": round(t_faiss_ms, 2), "status": "COMPLETE"},
    ]
    if query_org_b:
        fed_bucket = remote_result.match_bucket if remote_result else "FAILED"
        fed_lat = round(remote_result.latency_ms, 2) if remote_result else 0.0
        processing_steps.append({
            "step": f"Zero-Knowledge 32-Byte Z-Hash Query to Remote Org B (:8002) [{fed_bucket}]",
            "duration_ms": fed_lat,
            "status": "COMPLETE" if remote_result and remote_result.success else "SKIPPED",
        })

    return {
        "pipeline": {
            "image_size": list(image_size),
            "num_detections": len(detections),
            "embedding_dim": 512,
            "z_hash_payload_bytes": primary_zhash_bytes,
            "zhash_note": f"Z-Hash (256-bit / {primary_zhash_bytes} Bytes)",
        },
        "detections": detection_results,
        "local_match": {
            "org_url": settings.org_a_url,
            "match_bucket": primary.get("match_confidence", "NO_MATCH"),
            "record_id": primary.get("individual_id", "UNKNOWN"),
            "species": primary.get("species_name", "Plains Zebra"),
            "latency_ms": primary.get("latency_ms", 0.0),
            "query_id": primary.get("query_id", "QR-00000"),
        },
        "remote_match": {
            "org_url": settings.org_b_url,
            "match_bucket": remote_result.match_bucket if remote_result else "NO_MATCH",
            "record_id": remote_result.record_id if remote_result else None,
            "latency_ms": remote_result.latency_ms if remote_result else 0.0,
            "query_id": remote_result.query_id if remote_result else "",
            "bytes_transmitted": remote_result.bytes_transmitted if remote_result else 0,
        } if query_org_b else None,
        "audit": {
            "total_pipeline_ms": round(total_ms, 2),
            "bytes_sent_to_org_b": primary_zhash_bytes if query_org_b else 0,
            "raw_image_sent_to_org_b": False,
            "gps_sent_to_org_b": False,
            "processing_steps": processing_steps,
        },
    }
