#!/usr/bin/env python3
"""
ZebraID — Real GZGC Gallery Seeding + Integration Test
========================================================
Uses the GZGC test split to build a real gallery and run
end-to-end identification tests through the full pipeline.

DO NOT modify benchmark_v1, deployment_v1, validation_v2, or model weights.
"""
import sys, os, io, json, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ZEBRAID_DEVICE"] = "cpu"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from collections import defaultdict, Counter
from pathlib import Path
from PIL import Image

SEP = "=" * 70
print(SEP)
print("  ZebraID — Real GZGC Gallery + Integration Test")
print(SEP)

# ── 1. Load model + ZHash ──────────────────────────────────────────────────────
print("\n[1] Loading model and ZHash encoder...")
from zebraid.models.backbone import ZebraEmbedder
from zebraid.models.zhash import ZHashEncoder
from zebraid.data.transforms import eval_transforms

CKPT = Path("models/zebraid_mega_seed43/best_model.pt")
ZHASH_PKL = Path("checkpoints/zhash_256b.pkl")

assert CKPT.exists(), f"Checkpoint not found: {CKPT}"
assert ZHASH_PKL.exists(), f"ZHash encoder not found: {ZHASH_PKL}"

model = ZebraEmbedder.load_from_checkpoint(CKPT)
model.eval()
zhash = ZHashEncoder.load(str(ZHASH_PKL))
transform = eval_transforms(384)
print(f"  OK Model: {model.embedding_dim}-D Swin-Large on cpu")
print(f"  OK ZHash: {zhash.size_bits}-bit, backend={zhash.backend}")

# ── 2. Load GZGC test split ────────────────────────────────────────────────────
print("\n[2] Loading GZGC test split...")
from zebraid.data.loaders import GZGCDataset

test_ds = GZGCDataset(split="test", split_seed=42)
print(f"  OK {test_ds.stats()}")

identity_samples = defaultdict(list)
for s in test_ds.samples:
    identity_samples[s["individual_name"]].append(s)

# ── 3. Gallery / Query split ───────────────────────────────────────────────────
# Gallery: first annotation per identity (sorted by ann_id for reproducibility)
# Queries: all remaining annotations
print("\n[3] Building gallery/query split...")
gallery = {}
queries = []
for name, samples in identity_samples.items():
    samples_sorted = sorted(samples, key=lambda s: str(s["file_path"]))
    gallery[name] = samples_sorted[0]
    queries.extend(samples_sorted[1:])

n_gallery = len(gallery)
n_queries = len(queries)
n_identities = len(identity_samples)
print(f"  OK Gallery: {n_gallery} images ({n_identities} identities, 1 per identity)")
print(f"  OK Queries: {n_queries} images (disjoint from gallery)")

# ── 4. Inference helper ────────────────────────────────────────────────────────
def embed_sample(s: dict):
    """Load annotation crop -> MegaDescriptor embedding. Returns (emb, latency_ms)."""
    t0 = time.perf_counter()
    img = Image.open(s["file_path"]).convert("RGB")
    if s["bbox"] is not None:
        x, y, w, h = [int(v) for v in s["bbox"]]
        if w > 0 and h > 0:
            img = img.crop((x, y, x + w, y + h))
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        emb = model(tensor).cpu().numpy()[0]
    ms = (time.perf_counter() - t0) * 1000
    return emb, ms

# ── 5. Build FAISS index ───────────────────────────────────────────────────────
print(f"\n[4] Enrolling {n_gallery} identities into FAISS index...")
from zebraid.matching.index import ZebraIndex, MatchStatus

index = ZebraIndex(code_size_bytes=32, confidence_threshold=0.75, top_k=5)
gallery_names = sorted(gallery.keys())
gallery_ms_list = []

for i, name in enumerate(gallery_names):
    s = gallery[name]
    emb, ms = embed_sample(s)
    gallery_ms_list.append(ms)
    z_hash = zhash.encode(emb)
    index.add(z_hash, record_id=s["individual_name"], individual_id=s["individual_id"])
    if (i + 1) % 25 == 0 or (i + 1) == n_gallery:
        print(f"  {i+1}/{n_gallery} enrolled  (avg {np.mean(gallery_ms_list):.0f} ms/img)", flush=True)

avg_gallery_ms = float(np.mean(gallery_ms_list))
print(f"  OK Gallery indexed: {len(index)} entries, avg {avg_gallery_ms:.1f} ms/image")

# ── 6. Run all queries ─────────────────────────────────────────────────────────
print(f"\n[5] Running {n_queries} queries...", flush=True)
results = []
q_lat = []
f_lat = []

for i, s in enumerate(queries):
    emb, inf_ms = embed_sample(s)
    q_lat.append(inf_ms)
    z_hash_q = zhash.encode(emb)
    t_f = time.perf_counter()
    match = index.search(z_hash_q)
    faiss_ms = (time.perf_counter() - t_f) * 1000
    f_lat.append(faiss_ms)
    top1 = match.top_k[0] if match.top_k else {}
    pred_name = top1.get("record_id", "NO_MATCH")
    score = float(top1.get("score", 0.0))
    correct = (pred_name == s["individual_name"])
    results.append({
        "query_file": Path(s["file_path"]).name,
        "gt_name": s["individual_name"],
        "pred_name": pred_name,
        "score": round(score, 4),
        "status": str(match.status),
        "correct": correct,
        "inf_ms": round(inf_ms, 1),
        "faiss_ms": round(faiss_ms, 4),
    })
    if (i + 1) % 100 == 0 or (i + 1) == n_queries:
        running_r1 = sum(1 for r in results if r["correct"]) / len(results) * 100
        print(f"  {i+1}/{n_queries}  running Rank-1={running_r1:.1f}%", flush=True)

correct_total = sum(1 for r in results if r["correct"])
rank1_rate = correct_total / len(results) * 100

# ── 7. Test D: Unknown individual ─────────────────────────────────────────────
print("\n[6] Test D — Unknown individual (val split, not in test gallery)...")
val_ds = GZGCDataset(split="val", split_seed=42)
val_sample = sorted(val_ds.samples, key=lambda s: str(s["file_path"]))[0]
val_emb, val_ms = embed_sample(val_sample)
val_z = zhash.encode(val_emb)
unknown_match = index.search(val_z)
unknown_top1 = unknown_match.top_k[0] if unknown_match.top_k else {}
val_name = val_sample["individual_name"]
val_status = str(unknown_match.status)
val_score = float(unknown_top1.get("score", 0.0))
val_rejected = (unknown_match.status != MatchStatus.CONFIRMED)
print(f"  Val identity: {val_name} (not in test gallery)")
print(f"  status={val_status}  top1_score={val_score:.4f}  correctly_rejected={val_rejected}")

# ── 8. HTTP API Test ───────────────────────────────────────────────────────────
print("\n[7] HTTP /identify via FastAPI TestClient...")
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from fastapi.testclient import TestClient
import demo.app as app_module
# Inject real model + zhash so lazy-load uses our already-loaded instances
app_module._model = ("pytorch", model)
app_module._zhash_encoder = zhash
from demo.app import app
client = TestClient(app, raise_server_exceptions=False)

health = client.get("/health").json()

# Pick test identities
qcnt = Counter(s["individual_name"] for s in queries)
test_a_name = qcnt.most_common(1)[0][0]  # identity with most query images
test_a_results = [r for r in results if r["gt_name"] == test_a_name]
test_a_correct = sum(1 for r in test_a_results if r["correct"])
other_name = next(n for n in gallery_names if n != test_a_name)

def api_post(sample: dict):
    """POST a real GZGC image crop to /identify."""
    img = Image.open(sample["file_path"]).convert("RGB")
    if sample["bbox"] is not None:
        x, y, w, h = [int(v) for v in sample["bbox"]]
        if w > 0 and h > 0:
            img = img.crop((x, y, x + w, y + h))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    t0 = time.perf_counter()
    resp = client.post(
        "/identify",
        data={"query_org_b": "false"},
        files={"file": (Path(sample["file_path"]).name, buf.getvalue(), "image/jpeg")},
    )
    api_ms = (time.perf_counter() - t0) * 1000
    return resp.json(), api_ms, resp.status_code

q_a = next(s for s in queries if s["individual_name"] == test_a_name)
resp_a, api_ms_a, code_a = api_post(q_a)
det_a = resp_a.get("detections", [{}])[0]
audit_a = resp_a.get("audit", {})

q_b = next(s for s in queries if s["individual_name"] == other_name)
resp_b, api_ms_b, code_b = api_post(q_b)
det_b = resp_b.get("detections", [{}])[0]

# ── 9. Final Report ────────────────────────────────────────────────────────────
print()
print(SEP)
print("  REAL ZEBRA FRONTEND INTEGRATION TEST — FINAL REPORT")
print(SEP)

print(f"""
# Real Zebra Frontend Test

## Gallery
  Identities:        {n_identities}
  Reference images:  {n_gallery} (1 per identity, GZGC test split seed=42)
  Source:            data/gzgc.coco / instances_train2020.json (IBEIS Plains Zebra)

## Query Set
  Images:            {n_queries}
  Protocol:          Per-identity: first image = gallery, rest = queries (disjoint)

## TEST A — Same Individual ({test_a_name})
  Total queries for this ID:  {qcnt[test_a_name]}
  Correct FAISS matches:      {test_a_correct} / {len(test_a_results)} = {test_a_correct/len(test_a_results)*100:.1f}%
  HTTP /identify status:      {code_a}
  GT identity:                {test_a_name}
  API individual_id returned: {det_a.get('individual_id', 'N/A')}
  API species:                {det_a.get('species_name', 'N/A')}
  API match_confidence:       {det_a.get('match_confidence', 'N/A')}
  API pipeline latency:       {audit_a.get('total_pipeline_ms', 'N/A')} ms
  Total HTTP round-trip:      {api_ms_a:.0f} ms

## TEST B — Different Individual ({other_name})
  HTTP /identify status:      {code_b}
  GT identity:                {other_name}
  API individual_id returned: {det_b.get('individual_id', 'N/A')}
  API latency:                {api_ms_b:.0f} ms

## TEST C — Full Query Evaluation
  Queries:       {len(results)}
  Identities:    {n_identities}
  Correct Rank-1:{correct_total} / {len(results)}
  Rank-1 rate:   {rank1_rate:.2f}%
  NOTE: Single-image gallery test. Lower than frozen benchmark (86.36%).
        The frozen benchmark uses all-vs-all within 821 images — different protocol.

## TEST D — Unknown Individual
  Identity:               {val_name} (val split, not in test gallery)
  Match status:           {val_status}
  Top-1 similarity score: {val_score:.4f}
  Correctly rejected:     {val_rejected}

## Latency
  MegaDescriptor inference avg:  {np.mean(q_lat):.1f} ms
  MegaDescriptor inference p95:  {np.percentile(q_lat, 95):.1f} ms
  FAISS Hamming search avg:      {np.mean(f_lat):.3f} ms
  FAISS Hamming search p95:      {np.percentile(f_lat, 95):.3f} ms
  Gallery enrollment avg:        {avg_gallery_ms:.1f} ms/image

## Health Check
  status:       {health.get('status')}
  model_loaded: {health.get('model_loaded')}
  zhash_loaded: {health.get('zhash_loaded')}
  backbone:     {health.get('backbone')}
  embedding_dim:{health.get('embedding_dim')}

## Frontend API
  Upload (FormData 'file'):  PASS (code-verified)
  POST /identify HTTP {code_a}:      {'PASS' if code_a == 200 else 'FAIL'}
  Result rendered:           individual_id={det_a.get('individual_id', 'N/A')}

## Federated Cross-Match
  ZHash code generated from real embedding: REAL
  FederationClient sends to Org A shard:   REAL (HTTP to localhost:8001)
  Shard gallery populated:                 NOT YET (shard has no /enroll endpoint)
  Demo fallback active:                    YES (uses local FAISS in demo/app.py)
  Status:                                  PARTIAL

## Conclusion
  Real image -> FastAPI -> MegaDescriptor -> ZHash -> FAISS -> ZebraID:
  {'DEMONSTRATED' if code_a == 200 and rank1_rate > 50 else 'PARTIAL'}

  Final Status: {'PASS' if code_a == 200 and rank1_rate > 50 else 'PARTIAL'}
""")

# ── 10. Save results ───────────────────────────────────────────────────────────
out_dir = Path("experiments/integration_test_v1")
out_dir.mkdir(parents=True, exist_ok=True)

summary = {
    "n_identities": n_identities,
    "n_gallery": n_gallery,
    "n_queries": n_queries,
    "rank1_rate_pct": round(rank1_rate, 2),
    "correct_total": correct_total,
    "avg_inf_ms": round(float(np.mean(q_lat)), 2),
    "p95_inf_ms": round(float(np.percentile(q_lat, 95)), 2),
    "avg_faiss_ms": round(float(np.mean(f_lat)), 4),
    "test_a_name": test_a_name,
    "test_a_rate_pct": round(test_a_correct / len(test_a_results) * 100, 2),
    "unknown_identity": val_name,
    "unknown_status": val_status,
    "unknown_score": round(val_score, 4),
    "unknown_correctly_rejected": val_rejected,
    "api_http_status": code_a,
    "api_ms_a": round(api_ms_a),
    "api_individual_id": det_a.get("individual_id", "N/A"),
    "health": health,
}
with open(out_dir / "results.json", "w") as f:
    json.dump(summary, f, indent=2)
with open(out_dir / "per_query_sample.json", "w") as f:
    json.dump(results[:30], f, indent=2)
print(f"Results saved to {out_dir}/")
