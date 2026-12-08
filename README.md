# ZebraID

Individual zebra re-identification for conservation monitoring.

ZebraID matches zebra images to a local identity registry so field teams and parks can track individuals without relying on invasive tags. This repository contains the application package, a local demo, and supporting tooling.

> **IP notice.** Novel methods, model internals, training protocols, evaluation numbers, and manuscript materials are **not** documented here and are excluded from this repository. Those materials are held privately pending patent and publication review. Do not publish or share withheld research artifacts.

---

## What’s in this repo

| Path | Purpose |
| --- | --- |
| `zebraid/` | Core Python package (models, matching, registry, API helpers) |
| `demo/` | Local web demo (FastAPI + UI) |
| `demo_data/` | Small anonymized sample gallery and queries for the demo |
| `configs/` | Runtime / training configuration templates |
| `scripts/` | Utility scripts (demo seeding, validation helpers) |
| `tests/` | Automated tests |
| `assets/`, `public/` | Branding and static assets |
| `checkpoints/` | Demo registry / index artifacts (not full training weights) |

Local-only (gitignored): datasets under `data/`, model weights under `models/`, experiment outputs, paper sources, and detailed result archives.

---

## Requirements

- Python 3.11+
- PyTorch 2.2+ (CPU is fine for the demo)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Model weights are **not** shipped in git. Place your approved checkpoint where your local config expects it (typically under `models/`), then start the demo.

---

## Quick demo

```bash
# Optional: keep CPU deterministic for small machines
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export ZEBRAID_DEVICE=cpu

# Terminal 1 — API + UI
uvicorn demo.app:app --host 0.0.0.0 --port 8000

# Terminal 2 — seed a small demo gallery
python scripts/seed_demo_gallery.py --clear
```

Open [http://localhost:8000](http://localhost:8000). Try images from `demo_data/queries/`.

Health check:

```bash
curl http://localhost:8000/health
```

Docker (optional):

```bash
docker compose up --build
```

---

## Tests

```bash
pytest -q
```

---

## Privacy & deployment notes

- The demo keeps imagery and the identity registry on the machine that runs it.
- Do not commit real field imagery, GPS logs, or production registries.
- Treat checkpoints and any federation credentials as private.

---

## Citation & contact

Manuscript and formal citation details will be released after patent filing and peer review. For collaboration or licensing questions, contact the maintainers via the project owner.

This repository’s public surface is intended for demo and engineering use. Research claims and numbers belong in the private paper package, not in this README.
