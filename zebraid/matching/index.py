"""
zebraid/matching/index.py
ZebraIndex — FAISS-backed matching engine for Z-Hash codes.

Supports:
  - Exact matching (IndexFlatL2) for real dataset scale.
  - Approximate matching (IndexIVFPQ / HNSW) for scale simulation benchmarks.
  - Human-in-the-loop confidence thresholding: below the configured similarity
    threshold, returns NEEDS_REVIEW with a ranked candidate list rather than
    auto-confirming a match.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class MatchStatus(str, Enum):
    CONFIRMED = "CONFIRMED"          # similarity ≥ threshold → auto-confirm
    NEEDS_REVIEW = "NEEDS_REVIEW"    # similarity < threshold → human review
    NO_MATCH = "NO_MATCH"            # no candidates above floor threshold


@dataclass
class MatchResult:
    status: MatchStatus
    top_k: list[dict]               # [{"record_id": str, "score": float, "rank": int}]
    query_time_ms: float
    code_size_bytes: int


class ZebraIndex:
    """
    FAISS-backed index for Z-Hash matching.

    Args:
        embedding_dim:        Dimensionality of the full embedding (for reference).
        code_size_bytes:      Size of each Z-Hash code in bytes (e.g., 32 for 256b).
        index_type:           'flat_l2' | 'ivf_pq' | 'hnsw'.
        confidence_threshold: Minimum similarity score to auto-confirm a match.
                              Below this, result is tagged NEEDS_REVIEW.
        top_k:                Number of candidates to return.
        db_path:              Path to SQLite metadata database.
    """

    def __init__(
        self,
        code_size_bytes: int = 32,
        index_type: str = "flat_l2",
        confidence_threshold: float = 0.75,
        top_k: int = 5,
        db_path: str = ":memory:",
    ) -> None:
        if not FAISS_AVAILABLE:
            raise ImportError("faiss is required. Install faiss-cpu: pip install faiss-cpu")

        self.code_size_bytes = code_size_bytes
        self.index_type = index_type
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k

        # Binary codes are stored as byte arrays; FAISS binary index uses bits
        self.n_bits = code_size_bytes * 8

        # ── Build FAISS index ────────────────────────────────────────────────
        if index_type == "flat_l2":
            # Exact Hamming distance search over binary codes
            self._index = faiss.IndexBinaryFlat(self.n_bits)
        elif index_type == "ivf_pq":
            # Approximate: inverted file + product quantization
            # nlist = sqrt(N) rule of thumb; set to 100 for prototype
            quantizer = faiss.IndexBinaryFlat(self.n_bits)
            self._index = faiss.IndexBinaryIVF(quantizer, self.n_bits, nlist=100)
            self._index.nprobe = 10
        elif index_type == "hnsw":
            # HNSW does not have a binary variant in faiss-cpu;
            # use float32 index with binary codes unpacked to float
            self._use_hnsw_float = True
            self._index = faiss.IndexHNSWFlat(self.n_bits, 32)
        else:
            raise ValueError(f"Unknown index_type: {index_type}")

        self._use_hnsw_float = index_type == "hnsw"
        self._n_indexed = 0

        # ── SQLite metadata store ─────────────────────────────────────────────
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS gallery (
                faiss_id    INTEGER PRIMARY KEY,
                record_id   TEXT NOT NULL,
                individual_id INTEGER,
                population  INTEGER,
                extra_json  TEXT
            )
        """)
        self._db.commit()

    # ── Adding records ───────────────────────────────────────────────────────

    def add(
        self,
        z_hash: bytes,
        record_id: str,
        individual_id: Optional[int] = None,
        population: Optional[int] = None,
        extra: Optional[dict] = None,
    ) -> int:
        """
        Add a Z-Hash to the index.

        Args:
            z_hash:        Binary Z-Hash (bytes), length must equal code_size_bytes.
            record_id:     Opaque string ID for the record (returned in match results).
            individual_id: Optional integer individual ID.
            population:    Optional integer population label (0=A, 1=B).
            extra:         Optional dict of additional metadata.
        Returns:
            FAISS ID assigned to this record.
        """
        if len(z_hash) != self.code_size_bytes:
            raise ValueError(
                f"z_hash must be {self.code_size_bytes} bytes, got {len(z_hash)}"
            )
        code = np.frombuffer(z_hash, dtype=np.uint8).reshape(1, -1)

        if self._use_hnsw_float:
            vec = np.unpackbits(code, axis=1).astype(np.float32)
            self._index.add(vec)
        else:
            self._index.add(code)

        faiss_id = self._n_indexed
        self._n_indexed += 1

        self._db.execute(
            "INSERT INTO gallery VALUES (?, ?, ?, ?, ?)",
            (faiss_id, record_id, individual_id, population,
             json.dumps(extra) if extra else None),
        )
        self._db.commit()
        return faiss_id

    def add_batch(
        self,
        z_hashes: np.ndarray,
        record_ids: list[str],
        individual_ids: Optional[list[int]] = None,
        populations: Optional[list[int]] = None,
    ) -> None:
        """Add a batch of Z-Hash codes."""
        assert z_hashes.shape[0] == len(record_ids)
        z_hashes = z_hashes.astype(np.uint8)

        if self._use_hnsw_float:
            vecs = np.unpackbits(z_hashes, axis=1).astype(np.float32)
            self._index.add(vecs)
        else:
            self._index.add(z_hashes)

        rows = []
        for i, rid in enumerate(record_ids):
            faiss_id = self._n_indexed + i
            rows.append((
                faiss_id, rid,
                individual_ids[i] if individual_ids else None,
                populations[i] if populations else None,
                None,
            ))
        self._db.executemany("INSERT INTO gallery VALUES (?, ?, ?, ?, ?)", rows)
        self._db.commit()
        self._n_indexed += len(record_ids)


    # ── Searching ────────────────────────────────────────────────────────────

    def search(self, query_z_hash: bytes) -> MatchResult:
        """
        Search for the closest matching Z-Hash in the index.

        Args:
            query_z_hash: Binary Z-Hash (bytes), same size as indexed codes.
        Returns:
            MatchResult with status, top-k candidates, and timing.
        """
        t0 = time.perf_counter()
        if self._n_indexed == 0:
            return MatchResult(
                status=MatchStatus.NO_MATCH,
                top_k=[],
                query_time_ms=(time.perf_counter() - t0) * 1000,
                code_size_bytes=self.code_size_bytes,
            )

        code = np.frombuffer(query_z_hash, dtype=np.uint8).reshape(1, -1)

        if self._use_hnsw_float:
            vec = np.unpackbits(code, axis=1).astype(np.float32)
            distances, faiss_ids = self._index.search(vec, min(self.top_k, self._n_indexed))
        else:
            distances, faiss_ids = self._index.search(code, min(self.top_k, self._n_indexed))

        query_time_ms = (time.perf_counter() - t0) * 1000

        # Convert Hamming distances to similarity scores [0, 1]
        max_hamming = float(self.n_bits)
        candidates = []
        for rank, (dist, fid) in enumerate(
            zip(distances[0].tolist(), faiss_ids[0].tolist())
        ):
            if fid < 0:
                continue  # FAISS returns -1 for padding
            similarity = 1.0 - (dist / max_hamming)
            row = self._db.execute(
                "SELECT record_id, individual_id, population FROM gallery WHERE faiss_id=?",
                (fid,),
            ).fetchone()
            if row:
                candidates.append({
                    "record_id": row[0],
                    "individual_id": row[1],
                    "population": row[2],
                    "score": round(similarity, 4),
                    "rank": rank + 1,
                })

        # ── Human-in-the-loop threshold ──────────────────────────────────────
        if not candidates:
            status = MatchStatus.NO_MATCH
        elif candidates[0]["score"] >= self.confidence_threshold:
            status = MatchStatus.CONFIRMED
        else:
            status = MatchStatus.NEEDS_REVIEW

        return MatchResult(
            status=status,
            top_k=candidates,
            query_time_ms=round(query_time_ms, 3),
            code_size_bytes=self.code_size_bytes,
        )

    # ── Persistence ──────────────────────────────────────────────────────────


    def save_index(self, index_path: str | Path) -> None:
        """Save the FAISS index to disk."""
        if not FAISS_AVAILABLE:
            return
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if self._use_hnsw_float:
            faiss.write_index(self._index, str(index_path))
        else:
            faiss.write_index_binary(self._index, str(index_path))

    def load_index(self, index_path: str | Path) -> bool:
        """Load the FAISS index from disk if it exists."""
        if not FAISS_AVAILABLE:
            return False
        index_path = Path(index_path)
        if not index_path.exists():
            return False
        try:
            if self._use_hnsw_float:
                self._index = faiss.read_index(str(index_path))
            else:
                self._index = faiss.read_index_binary(str(index_path))
            self._n_indexed = self._index.ntotal
            return True
        except Exception as e:
            return False

    def __len__(self) -> int:
        return self._n_indexed


class ZebraRegistry:
    """
    Production-ready persistent registry for individual zebra identities.
    
    Provides:
      - Continuous identity tracking (ZEB-0001, ZEB-0002, ...)
      - Automatic matching vs new-individual enrollment
      - FAISS binary index persistence (.index file)
      - SQLite metadata persistence (.db file)
      - Sighting history and audit logging
    """

    def __init__(
        self,
        db_path: str | Path = "checkpoints/registry.db",
        index_path: str | Path = "checkpoints/registry.index",
        code_size_bytes: int = 32,
        confidence_threshold: float = 0.68,
        review_threshold: float = 0.58,
        top_k: int = 15,
    ) -> None:

        self.db_path = Path(db_path)
        self.index_path = Path(index_path)
        self.code_size_bytes = code_size_bytes
        self.confidence_threshold = confidence_threshold
        self.review_threshold = review_threshold
        self.top_k = top_k
        self.n_bits = code_size_bytes * 8

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        # ── Database Initialization ──────────────────────────────────────────
        self._db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._create_tables()

        # ── FAISS Index Initialization ───────────────────────────────────────
        self._init_index()

    def _create_tables(self) -> None:
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS zebra_registry (
                zebra_id             TEXT PRIMARY KEY,
                individual_name      TEXT,
                species              TEXT DEFAULT 'Plains Zebra',
                first_seen           TEXT,
                last_seen            TEXT,
                observation_count    INTEGER DEFAULT 1,
                reference_image_path TEXT,
                z_hash_hex           TEXT,
                extra_json           TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS zebra_sightings (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                zebra_id         TEXT,
                timestamp        TEXT,
                similarity_score REAL,
                image_path       TEXT,
                bbox_json        TEXT,
                FOREIGN KEY(zebra_id) REFERENCES zebra_registry(zebra_id)
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS gallery_mapping (
                faiss_id INTEGER PRIMARY KEY,
                zebra_id TEXT NOT NULL,
                FOREIGN KEY(zebra_id) REFERENCES zebra_registry(zebra_id)
            )
        """)
        self._db.commit()

    def _init_index(self) -> None:
        if not FAISS_AVAILABLE:
            raise ImportError("faiss is required for ZebraRegistry.")
        
        # Check if index file exists and is valid
        loaded = False
        if self.index_path.exists():
            try:
                self._index = faiss.read_index_binary(str(self.index_path))
                loaded = True
            except Exception:
                loaded = False

        if not loaded:
            self._index = faiss.IndexBinaryFlat(self.n_bits)
            # Rebuild from database if database has records
            self._rebuild_index_from_db()

    def _rebuild_index_from_db(self) -> None:
        rows = self._db.execute(
            "SELECT g.faiss_id, r.z_hash_hex FROM gallery_mapping g JOIN zebra_registry r ON g.zebra_id = r.zebra_id ORDER BY g.faiss_id"
        ).fetchall()
        if not rows:
            return
        
        codes = []
        for fid, hex_str in rows:
            if hex_str:
                codes.append(np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8))
        if codes:
            arr = np.stack(codes, axis=0)
            self._index = faiss.IndexBinaryFlat(self.n_bits)
            self._index.add(arr)
            self._save_index()

    def _save_index(self) -> None:
        if FAISS_AVAILABLE and self._index is not None:
            faiss.write_index_binary(self._index, str(self.index_path))

    def _generate_next_zebra_id(self) -> str:
        rows = self._db.execute("SELECT zebra_id FROM zebra_registry").fetchall()
        max_num = 0
        for (zid,) in rows:
            if zid and zid.startswith("ZEB-"):
                try:
                    num = int(zid.split("-")[1])
                    if num > max_num:
                        max_num = num
                except (IndexError, ValueError):
                    pass
        return f"ZEB-{max_num + 1:04d}"

    def search(self, query_z_hash: bytes) -> MatchResult:
        t0 = time.perf_counter()
        if self._index.ntotal == 0:
            return MatchResult(
                status=MatchStatus.NO_MATCH,
                top_k=[],
                query_time_ms=(time.perf_counter() - t0) * 1000,
                code_size_bytes=self.code_size_bytes,
            )

        code = np.frombuffer(query_z_hash, dtype=np.uint8).reshape(1, -1)
        k = min(max(self.top_k, 15), self._index.ntotal)
        distances, faiss_ids = self._index.search(code, k)
        query_time_ms = (time.perf_counter() - t0) * 1000

        max_hamming = float(self.n_bits)
        unique_candidates = {}
        for rank, (dist, fid) in enumerate(zip(distances[0].tolist(), faiss_ids[0].tolist())):
            if fid < 0:
                continue
            similarity = 1.0 - (dist / max_hamming)
            row = self._db.execute(
                """
                SELECT r.zebra_id, r.individual_name, r.species, r.observation_count, r.first_seen, r.last_seen
                FROM gallery_mapping g
                JOIN zebra_registry r ON g.zebra_id = r.zebra_id
                WHERE g.faiss_id = ?
                """,
                (fid,),
            ).fetchone()
            if row:
                zid = row[0]
                if zid not in unique_candidates or similarity > unique_candidates[zid]["score"]:
                    unique_candidates[zid] = {
                        "zebra_id": zid,
                        "record_id": zid,
                        "individual_name": row[1] or zid,
                        "species": row[2],
                        "observation_count": row[3],
                        "first_seen": row[4],
                        "last_seen": row[5],
                        "score": round(similarity, 4),
                        "hamming_distance": int(dist),
                    }

        candidates = sorted(list(unique_candidates.values()), key=lambda c: c["score"], reverse=True)
        for r, c in enumerate(candidates, start=1):
            c["rank"] = r

        if not candidates:
            status = MatchStatus.NO_MATCH
        elif candidates[0]["score"] >= self.confidence_threshold:
            status = MatchStatus.CONFIRMED
        elif candidates[0]["score"] >= self.review_threshold:
            status = MatchStatus.NEEDS_REVIEW
        else:
            status = MatchStatus.NO_MATCH

        return MatchResult(
            status=status,
            top_k=candidates,
            query_time_ms=round(query_time_ms, 3),
            code_size_bytes=self.code_size_bytes,
        )

    def enroll(
        self,
        z_hash: bytes,
        zebra_id: Optional[str] = None,
        individual_name: Optional[str] = None,
        species: str = "Plains Zebra",
        reference_image_path: Optional[str] = None,
        extra: Optional[dict] = None,
    ) -> str:
        """Explicitly enroll an individual into the registry."""
        if len(z_hash) != self.code_size_bytes:
            raise ValueError(f"z_hash must be {self.code_size_bytes} bytes, got {len(z_hash)}")
        
        assigned_id = zebra_id or self._generate_next_zebra_id()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # Check if zebra_id already exists in registry
        existing = self._db.execute(
            "SELECT zebra_id FROM zebra_registry WHERE zebra_id = ?", (assigned_id,)
        ).fetchone()

        code = np.frombuffer(z_hash, dtype=np.uint8).reshape(1, -1)
        faiss_id = self._index.ntotal
        self._index.add(code)

        if existing:
            # Update existing
            self._db.execute(
                """
                UPDATE zebra_registry
                SET last_seen = ?, observation_count = observation_count + 1
                WHERE zebra_id = ?
                """,
                (now, assigned_id),
            )
        else:
            # Insert new record
            self._db.execute(
                """
                INSERT INTO zebra_registry (
                    zebra_id, individual_name, species, first_seen, last_seen,
                    observation_count, reference_image_path, z_hash_hex, extra_json
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    assigned_id,
                    individual_name or assigned_id,
                    species,
                    now,
                    now,
                    reference_image_path,
                    z_hash.hex(),
                    json.dumps(extra) if extra else None,
                ),
            )

        self._db.execute(
            "INSERT INTO gallery_mapping (faiss_id, zebra_id) VALUES (?, ?)",
            (faiss_id, assigned_id),
        )
        self._db.execute(
            """
            INSERT INTO zebra_sightings (zebra_id, timestamp, similarity_score, image_path, bbox_json)
            VALUES (?, ?, 1.0, ?, ?)
            """,
            (assigned_id, now, reference_image_path, json.dumps(extra.get("bbox") if extra else None)),
        )
        self._db.commit()
        self._save_index()
        return assigned_id

    def match_or_enroll(
        self,
        z_hash: bytes,
        species: str = "Plains Zebra",
        image_path: Optional[str] = None,
        bbox: Optional[list] = None,
        extra: Optional[dict] = None,
    ) -> dict:
        """
        Identify a zebra by Z-Hash using an accurate 3-tier biometric decision model:
          - Score >= confidence_threshold (0.65): STRONG_MATCH (Auto-confirmed, updates sighting & adds vector exemplar)
          - review_threshold (0.55) <= Score < confidence_threshold (0.65): AMBIGUOUS_MATCH (NEEDS_REVIEW)
          - Score < review_threshold (0.55) or empty DB: NEW_INDIVIDUAL (Auto-registers new ZEB-XXXX)
        """
        search_res = self.search(z_hash)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        top = search_res.top_k[0] if search_res.top_k else None

        if top and top["score"] >= self.confidence_threshold:
            # Tier 1: Strong Match -> Auto-confirm
            matched_id = top["zebra_id"]
            self._db.execute(
                """
                UPDATE zebra_registry
                SET last_seen = ?, observation_count = observation_count + 1
                WHERE zebra_id = ?
                """,
                (now, matched_id),
            )
            self._db.execute(
                """
                INSERT INTO zebra_sightings (zebra_id, timestamp, similarity_score, image_path, bbox_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (matched_id, now, top["score"], image_path, json.dumps(bbox)),
            )

            # Online Multi-Exemplar Learning: Add confirmed vector to FAISS gallery
            code = np.frombuffer(z_hash, dtype=np.uint8).reshape(1, -1)
            faiss_id = self._index.ntotal
            self._index.add(code)
            self._db.execute(
                "INSERT INTO gallery_mapping (faiss_id, zebra_id) VALUES (?, ?)",
                (faiss_id, matched_id),
            )
            self._db.commit()
            self._save_index()

            updated = self._db.execute(
                "SELECT observation_count, first_seen, last_seen, species, individual_name FROM zebra_registry WHERE zebra_id = ?",
                (matched_id,),
            ).fetchone()

            return {
                "zebra_id": matched_id,
                "individual_name": updated[4] if updated else matched_id,
                "is_new": False,
                "needs_review": False,
                "match_status": "CONFIRMED",
                "match_confidence": "STRONG_MATCH",
                "similarity_score": top["score"],
                "hamming_distance": top["hamming_distance"],
                "observation_count": updated[0] if updated else top["observation_count"] + 1,
                "species_name": updated[3] if updated else top["species"],
                "first_seen": updated[1] if updated else top["first_seen"],
                "last_seen": updated[2] if updated else now,
                "candidates": search_res.top_k,
                "query_time_ms": search_res.query_time_ms,
            }
        elif top and top["score"] >= self.review_threshold:
            # Tier 2: Ambiguous Match -> Flag for Human Review (DO NOT auto-merge)
            candidate_id = top["zebra_id"]
            cand_info = self._db.execute(
                "SELECT observation_count, first_seen, last_seen, species, individual_name, reference_image_path FROM zebra_registry WHERE zebra_id = ?",
                (candidate_id,),
            ).fetchone()

            return {
                "zebra_id": candidate_id,
                "individual_name": cand_info[4] if cand_info else candidate_id,
                "is_new": False,
                "needs_review": True,
                "match_status": "NEEDS_REVIEW",
                "match_confidence": "AMBIGUOUS_MATCH",
                "similarity_score": top["score"],
                "hamming_distance": top["hamming_distance"],
                "observation_count": cand_info[0] if cand_info else top["observation_count"],
                "species_name": cand_info[3] if cand_info else top["species"],
                "first_seen": cand_info[1] if cand_info else top["first_seen"],
                "last_seen": cand_info[2] if cand_info else now,
                "reference_image_path": cand_info[5] if cand_info else None,
                "candidates": search_res.top_k,
                "query_time_ms": search_res.query_time_ms,
            }
        else:
            # Tier 3: Low similarity / Unrelated -> Auto-enroll new individual
            new_id = self.enroll(
                z_hash=z_hash,
                species=species,
                reference_image_path=image_path,
                extra={"bbox": bbox, **(extra or {})},
            )
            top_score = top["score"] if top else 1.0
            top_hamming = top["hamming_distance"] if top else 0

            return {
                "zebra_id": new_id,
                "individual_name": new_id,
                "is_new": True,
                "needs_review": False,
                "match_status": "NEW_REGISTRATION",
                "match_confidence": "NEW_INDIVIDUAL",
                "similarity_score": top_score,
                "hamming_distance": top_hamming,
                "observation_count": 1,
                "species_name": species,
                "first_seen": now,
                "last_seen": now,
                "candidates": search_res.top_k,
                "query_time_ms": search_res.query_time_ms,
            }

    def confirm_review_match(
        self,
        zebra_id: str,
        similarity_score: float = 1.0,
        image_path: Optional[str] = None,
        bbox: Optional[list] = None,
        z_hash: Optional[bytes] = None,
    ) -> dict:
        """Explicitly confirm an ambiguous match from human review and add exemplar vector."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._db.execute(
            """
            UPDATE zebra_registry
            SET last_seen = ?, observation_count = observation_count + 1
            WHERE zebra_id = ?
            """,
            (now, zebra_id),
        )
        self._db.execute(
            """
            INSERT INTO zebra_sightings (zebra_id, timestamp, similarity_score, image_path, bbox_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (zebra_id, now, similarity_score, image_path, json.dumps(bbox)),
        )

        if z_hash and len(z_hash) == self.code_size_bytes:
            code = np.frombuffer(z_hash, dtype=np.uint8).reshape(1, -1)
            faiss_id = self._index.ntotal
            self._index.add(code)
            self._db.execute(
                "INSERT INTO gallery_mapping (faiss_id, zebra_id) VALUES (?, ?)",
                (faiss_id, zebra_id),
            )
            self._save_index()

        self._db.commit()
        return self.get_zebra(zebra_id)

    def get_all_zebras(self) -> list[dict]:
        rows = self._db.execute(
            """
            SELECT zebra_id, individual_name, species, first_seen, last_seen, observation_count, reference_image_path, z_hash_hex
            FROM zebra_registry ORDER BY zebra_id
            """
        ).fetchall()
        cols = ["zebra_id", "individual_name", "species", "first_seen", "last_seen", "observation_count", "reference_image_path", "z_hash_hex"]
        return [dict(zip(cols, r)) for r in rows]

    def get_zebra(self, zebra_id: str) -> Optional[dict]:
        row = self._db.execute(
            """
            SELECT zebra_id, individual_name, species, first_seen, last_seen, observation_count, reference_image_path, z_hash_hex, extra_json
            FROM zebra_registry WHERE zebra_id = ?
            """,
            (zebra_id,),
        ).fetchone()
        if not row:
            return None
        cols = ["zebra_id", "individual_name", "species", "first_seen", "last_seen", "observation_count", "reference_image_path", "z_hash_hex", "extra_json"]
        res = dict(zip(cols, row))
        
        sightings = self._db.execute(
            "SELECT id, timestamp, similarity_score, image_path, bbox_json FROM zebra_sightings WHERE zebra_id = ? ORDER BY timestamp DESC",
            (zebra_id,),
        ).fetchall()
        s_cols = ["id", "timestamp", "similarity_score", "image_path", "bbox_json"]
        res["sightings"] = [dict(zip(s_cols, s)) for s in sightings]
        return res

    def clear(self) -> None:
        """Purges all registered individuals, sightings, and resets vector index."""
        self._db.execute("DELETE FROM zebra_sightings")
        self._db.execute("DELETE FROM gallery_mapping")
        self._db.execute("DELETE FROM zebra_registry")
        self._db.commit()
        if FAISS_AVAILABLE:
            self._index = faiss.IndexBinaryFlat(self.n_bits)
            self._save_index()

    def reset_database(self) -> None:
        """Alias for clear()."""
        self.clear()

    def __len__(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM zebra_registry").fetchone()
        return row[0] if row else 0

