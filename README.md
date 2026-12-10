<p align="center">
  <img src="assets/branding/zebraid_logo_perfect.png" alt="ZebraID" width="220"/>
</p>

<h1 align="center">ZebraID</h1>

<p align="center">
  <strong>Individual zebra re-identification for conservation monitoring</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Demo-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Status-Research%20demo-0B3D2E" alt="Status"/>
</p>

<p align="center">
  <img src="assets/media/hero_biometric_scan.jpg" alt="Zebra in the field" width="920"/>
</p>

ZebraID matches a zebra photo to a local identity registry so parks and field teams can track individuals without invasive tags. Upload a flank image, get a ranked match (or enroll a new animal), and keep imagery on the machine that runs the service.

> Novel training recipes, full manuscript text, and private evaluation archives are held separately pending patent and publication review. This README shows the public demo surface plus selected result figures.

---

## Highlights

- **Local-first matching** — registry and imagery stay on your machine
- **Compact descriptors** — dense embeddings plus a small binary code for fast lookup
- **Cross-population evaluation** — Plains and Grévy’s zebra cohorts
- **Working demo** — FastAPI UI under `demo/`

---

## How it works

From a stripe crop to a compact biometric code, then a Hamming-distance gallery match:

<p align="center">
  <img src="assets/figures/biometric_fingerprint.png" alt="Stripe crop to compact biometric descriptor" width="920"/>
</p>

<p align="center"><em>Illustrative pipeline: crop → learned vector → compact binary descriptor → nearest gallery match.</em></p>

---

## Results

Selected evaluation figures. Exact protocols and full tables live in the private paper package.

### Descriptor size vs accuracy

Compact codes keep strong Rank-1 while cutting payload size dramatically versus a full float vector.

<p align="center">
  <img src="assets/figures/compression.png" alt="Compression vs Rank-1 and mAP" width="920"/>
</p>

<p align="center">
  <img src="assets/figures/rank1_vs_size.png" alt="Rank-1 vs representation size" width="520"/>
  &nbsp;
  <img src="assets/figures/payload_vs_rank1.png" alt="Payload vs Rank-1" width="380"/>
</p>

### Mixed training contrast

Difference when training on mixed populations versus a plains-only setup (positive = mixed helps):

<p align="center">
  <img src="assets/figures/contrasts.png" alt="Mixed vs plains-only contrasts" width="920"/>
</p>

### Cross-population summary

<p align="center">
  <img src="assets/figures/cross_population.png" alt="Cross-population performance summary" width="720"/>
</p>

### Test exposure audit

Photo-level listing check for the original vs photo-disjoint test construction:

<p align="center">
  <img src="assets/figures/exposure.png" alt="Test-set exposure audit" width="920"/>
</p>

### Matching scale

Local scan time as the synthetic gallery grows (packed vs unpacked codes):

<p align="center">
  <img src="assets/figures/scaling.png" alt="Scan latency vs gallery size" width="720"/>
</p>

<p align="center">
  <img src="assets/figures/storage_scaling.png" alt="Storage scaling" width="520"/>
</p>

---

## Repository layout

```text
ZebraID/
├── README.md
├── assets/
│   ├── branding/     # Logo & favicons
│   ├── media/        # Hero imagery
│   └── figures/      # README result charts
├── zebraid/          # Core package
├── demo/             # FastAPI + web UI
├── demo_data/        # Sample gallery & queries
├── configs/          # Config templates
├── scripts/          # Demo & utility scripts
├── tests/            # Automated tests
├── public/           # Static web assets
└── checkpoints/      # Demo registry artifacts
```

Local-only (gitignored): `data/`, `models/`, `paper/`, `experiments/`, `results/`, `training_outputs/`, and related research archives.

---

## Quick start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Model weights are **not** in git. Place your approved checkpoint under `models/` as your local config expects, then start the demo.

### 2. Run the demo

```bash
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export ZEBRAID_DEVICE=cpu

# Terminal 1 — API + UI
uvicorn demo.app:app --host 0.0.0.0 --port 8000

# Terminal 2 — seed a small demo gallery
python scripts/seed_demo_gallery.py --clear
```

Open [http://localhost:8000](http://localhost:8000) and try images from `demo_data/queries/`.

```bash
curl http://localhost:8000/health
```

### Docker

```bash
docker compose up --build
```

### Tests

```bash
pytest -q
```

---

## Privacy

- Keep field imagery, GPS logs, and production registries out of git
- Treat checkpoints and any federation credentials as private
- The demo is designed for local evaluation, not public data upload

---

## Citation & contact

Formal citation details will ship with the paper after patent filing and peer review. For collaboration or licensing, contact the project maintainer.

---

<p align="center">
  <sub>ZebraID · conservation biometrics · local-first re-identification</sub>
</p>
