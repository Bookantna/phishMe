from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self

import numpy as np

from phishme.dom_card import DistilledDomCard
from phishme.rag.brands import BrandMatch, BrandRegistry
from phishme.rag.embedder import Embedder, normalize_vectors

EVIDENCE_STORE_SCHEMA = "phishme-evidence-store-v1"
_FTS_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


@dataclass(frozen=True)
class PrecedentMatch:
    """Single Case Precedent retrieved from the hybrid SQLite FTS5 + FAISS store."""

    precedent_id: str
    sample_id: str
    label: int
    registrable_domain: str
    title: str
    split: str
    leakage_group: str
    rrf_score: float
    dense_score: float
    bm25_rank: int | None
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "precedent_id": self.precedent_id,
            "sample_id": self.sample_id,
            "label": self.label,
            "registrable_domain": self.registrable_domain,
            "title": self.title,
            "split": self.split,
            "leakage_group": self.leakage_group,
            "rrf_score": round(float(self.rrf_score), 6),
            "dense_score": round(float(self.dense_score), 4),
            "bm25_rank": self.bm25_rank,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class RetrievalBundle:
    """Combined Brand Registry + Case Precedent retrieval results for one DistilledDomCard."""

    brand_matches: tuple[BrandMatch, ...]
    precedent_matches: tuple[PrecedentMatch, ...]

    def valid_evidence_ids(self) -> frozenset[str]:
        ids = [m.brand_id for m in self.brand_matches]
        ids.extend(m.precedent_id for m in self.precedent_matches)
        return frozenset(ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand_matches": [m.to_dict() for m in self.brand_matches],
            "precedent_matches": [m.to_dict() for m in self.precedent_matches],
        }

    def to_prompt_text(self, *, max_summary_chars: int | None = None) -> str:
        lines = ["=== RETRIEVED EVIDENCE STORE ==="]
        if not self.brand_matches and not self.precedent_matches:
            lines.append("No matching Brand Profiles or Case Precedents retrieved.")
            lines.append("=== END EVIDENCE STORE ===")
            return "\n".join(lines)

        if self.brand_matches:
            lines.append("[Brand Registry]")
            for bm in self.brand_matches:
                official = ", ".join(bm.official_domains[:4])
                sigs = ", ".join(bm.matched_signals)
                lines.append(
                    f"- [{bm.brand_id}] {bm.brand_name} ({bm.category}) | "
                    f"relation={bm.relation} | domain_mismatch={str(bm.domain_mismatch).lower()} | "
                    f"official_domains={official} | signals={sigs}"
                )

        if self.precedent_matches:
            lines.append("[Case Precedents]")
            for pm in self.precedent_matches:
                label_name = "phishing" if pm.label == 1 else "benign"
                summary = pm.summary if max_summary_chars is None else pm.summary[: max(0, max_summary_chars)]
                lines.append(
                    f"- [{pm.precedent_id}] label={label_name} | domain={pm.registrable_domain} | "
                    f"sim={pm.dense_score:.2f} | summary={summary.strip() or 'omitted'}"
                )

        lines.append("=== END EVIDENCE STORE ===")
        return "\n".join(lines)


@dataclass(frozen=True)
class LeakageAuditReport:
    """Result of verifying zero split/group/domain leakage between Evidence Store and eval rows."""

    passed: bool
    indexed_splits: tuple[str, ...]
    sample_id_overlap: int
    domain_overlap: int
    leakage_group_overlap: int
    non_train_rows: int
    details: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "indexed_splits": list(self.indexed_splits),
            "sample_id_overlap": self.sample_id_overlap,
            "domain_overlap": self.domain_overlap,
            "leakage_group_overlap": self.leakage_group_overlap,
            "non_train_rows": self.non_train_rows,
            "details": self.details,
        }


class EvidenceStore:
    """Zero-daemon embedded Dual Evidence Store: Brand Registry + SQLite FTS5 + FAISS."""

    def __init__(
        self,
        *,
        store_dir: Path,
        conn: sqlite3.Connection,
        faiss_index: Any,
        embedder: Embedder,
        brand_registry: BrandRegistry,
        manifest: dict[str, Any],
    ) -> None:
        self._store_dir = Path(store_dir)
        self._conn = conn
        self._faiss_index = faiss_index
        self._embedder = embedder
        self._brand_registry = brand_registry
        self._manifest = manifest

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    @property
    def brand_registry(self) -> BrandRegistry:
        return self._brand_registry

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @classmethod
    def build(
        cls,
        records: Sequence[Mapping[str, Any]],
        *,
        embedder: Embedder,
        output_dir: Path | str,
        brand_registry: BrandRegistry | None = None,
        allowed_build_splits: tuple[str, ...] = ("train",),
    ) -> EvidenceStore:
        """Build a deterministic SQLite FTS5 + FAISS Case Precedent Index on disk."""
        faiss = _require_faiss()
        registry = brand_registry or BrandRegistry.load_default()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        db_path = out / "precedents.sqlite"
        faiss_path = out / "precedents.faiss"
        manifest_path = out / "manifest.json"
        if db_path.exists():
            db_path.unlink()
        if faiss_path.exists():
            faiss_path.unlink()

        allowed_set = frozenset(allowed_build_splits)
        prepared_rows: list[dict[str, Any]] = []
        seen_samples: set[str] = set()

        for row in records:
            split = str(row.get("split", "train")).strip().lower()
            if split not in allowed_set:
                raise ValueError(
                    f"refusing to index split {split!r}; allowed_build_splits={sorted(allowed_set)}"
                )
            sample_id = str(row["sample_id"]).strip()
            if not sample_id:
                raise ValueError("precedent record missing sample_id")
            if sample_id in seen_samples:
                continue
            seen_samples.add(sample_id)

            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"invalid precedent label {label!r} for {sample_id!r}")

            raw_card = row["dom_card"]
            card = raw_card if isinstance(raw_card, DistilledDomCard) else DistilledDomCard.from_dict(raw_card)
            leakage_group = str(row.get("leakage_group") or row.get("group") or card.registrable_domain).strip()
            if not leakage_group:
                raise ValueError(f"precedent {sample_id!r} missing leakage_group")

            precedent_id = f"prec:{sample_id[:12]}"
            retrieval_text = card.to_retrieval_text()
            summary = _compact_summary(card)
            prepared_rows.append(
                {
                    "precedent_id": precedent_id,
                    "sample_id": sample_id,
                    "split": split,
                    "leakage_group": leakage_group,
                    "registrable_domain": card.registrable_domain,
                    "label": label,
                    "title": card.title,
                    "summary": summary,
                    "card_json": json.dumps(card.to_dict(), sort_keys=True, separators=(",", ":")),
                    "retrieval_text": retrieval_text,
                }
            )

        texts = [item["retrieval_text"] for item in prepared_rows]
        if texts:
            vectors = normalize_vectors(embedder.embed(texts), embedder.dimension)
        else:
            vectors = np.empty((0, embedder.dimension), dtype=np.float32)

        index = faiss.IndexFlatIP(embedder.dimension)
        if len(vectors) > 0:
            index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        faiss.write_index(index, str(faiss_path))

        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE precedents (
                vector_pos INTEGER PRIMARY KEY,
                precedent_id TEXT UNIQUE NOT NULL,
                sample_id TEXT UNIQUE NOT NULL,
                split TEXT NOT NULL,
                leakage_group TEXT NOT NULL,
                registrable_domain TEXT NOT NULL,
                label INTEGER NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                card_json TEXT NOT NULL,
                retrieval_text TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_prec_split_group ON precedents(split, leakage_group)")
        conn.execute("CREATE INDEX idx_prec_domain ON precedents(registrable_domain)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE precedents_fts USING fts5(
                retrieval_text,
                content='precedents',
                content_rowid='vector_pos'
            )
            """
        )

        for pos, item in enumerate(prepared_rows):
            conn.execute(
                """
                INSERT INTO precedents (
                    vector_pos, precedent_id, sample_id, split, leakage_group,
                    registrable_domain, label, title, summary, card_json, retrieval_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pos,
                    item["precedent_id"],
                    item["sample_id"],
                    item["split"],
                    item["leakage_group"],
                    item["registrable_domain"],
                    item["label"],
                    item["title"],
                    item["summary"],
                    item["card_json"],
                    item["retrieval_text"],
                ),
            )
            conn.execute(
                "INSERT INTO precedents_fts(rowid, retrieval_text) VALUES (?, ?)",
                (pos, item["retrieval_text"]),
            )
        conn.commit()

        split_counts: dict[str, int] = {}
        label_counts = {"benign": 0, "phishing": 0}
        for item in prepared_rows:
            split_counts[item["split"]] = split_counts.get(item["split"], 0) + 1
            if item["label"] == 1:
                label_counts["phishing"] += 1
            else:
                label_counts["benign"] += 1

        manifest = {
            "schema": EVIDENCE_STORE_SCHEMA,
            "row_count": len(prepared_rows),
            "split_counts": dict(sorted(split_counts.items())),
            "label_counts": label_counts,
            "embedder_model_id": embedder.model_id,
            "embedding_dimension": int(embedder.dimension),
            "brand_registry_sha256": registry.sha256,
            "sqlite_sha256": _sha256_file(db_path),
            "faiss_sha256": _sha256_file(faiss_path),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        return cls(
            store_dir=out,
            conn=conn,
            faiss_index=index,
            embedder=embedder,
            brand_registry=registry,
            manifest=manifest,
        )

    @classmethod
    def open(
        cls,
        store_dir: Path | str,
        *,
        embedder: Embedder,
        brand_registry: BrandRegistry | None = None,
        verify_hashes: bool = True,
    ) -> EvidenceStore:
        """Open a persisted Evidence Store and verify its manifest & artifact hashes."""
        faiss = _require_faiss()
        root = Path(store_dir)
        manifest_path = root / "manifest.json"
        db_path = root / "precedents.sqlite"
        faiss_path = root / "precedents.faiss"

        if not manifest_path.exists() or not db_path.exists() or not faiss_path.exists():
            raise FileNotFoundError(f"incomplete Evidence Store at {root}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != EVIDENCE_STORE_SCHEMA:
            raise ValueError(f"unsupported Evidence Store schema: {manifest.get('schema')!r}")
        if int(manifest["embedding_dimension"]) != int(embedder.dimension):
            raise ValueError(
                f"embedder dimension {embedder.dimension} does not match store dimension "
                f"{manifest['embedding_dimension']}"
            )
        if verify_hashes:
            if _sha256_file(db_path) != manifest.get("sqlite_sha256"):
                raise ValueError("precedents.sqlite SHA-256 mismatch")
            if _sha256_file(faiss_path) != manifest.get("faiss_sha256"):
                raise ValueError("precedents.faiss SHA-256 mismatch")

        registry = brand_registry or BrandRegistry.load_default()
        index = faiss.read_index(str(faiss_path))
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return cls(
            store_dir=root,
            conn=conn,
            faiss_index=index,
            embedder=embedder,
            brand_registry=registry,
            manifest=manifest,
        )

    def retrieve(
        self,
        card: DistilledDomCard,
        *,
        exclude_leakage_group: str | None = None,
        allowed_splits: tuple[str, ...] = ("train",),
        top_k_brands: int = 3,
        top_k_precedents: int = 4,
        use_dense_brand_fallback: bool = False,
    ) -> RetrievalBundle:
        """Retrieve Brand Profiles and hybrid BM25 + FAISS Case Precedents with leakage filtering.

        The dense brand fallback is off by default: it filled empty slots with topically similar brands
        (e.g. unrelated banks for a sunglasses shop) labelled ``domain_mismatch=true``, which reads as
        impersonation evidence when there is none.
        """
        brand_matches = tuple(
            self._brand_registry.match(
                card,
                top_k=top_k_brands,
                embedder=self._embedder if use_dense_brand_fallback else None,
            )
        )
        precedent_matches = tuple(
            self._retrieve_precedents(
                card,
                exclude_leakage_group=exclude_leakage_group,
                allowed_splits=allowed_splits,
                top_k=top_k_precedents,
            )
        )
        return RetrievalBundle(brand_matches=brand_matches, precedent_matches=precedent_matches)

    def _retrieve_precedents(
        self,
        card: DistilledDomCard,
        *,
        exclude_leakage_group: str | None,
        allowed_splits: tuple[str, ...],
        top_k: int,
    ) -> list[PrecedentMatch]:
        if top_k <= 0 or not allowed_splits or self._faiss_index.ntotal == 0:
            return []

        query_text = card.to_retrieval_text()
        candidate_pool = min(int(self._faiss_index.ntotal), max(top_k * 8, 32))

        # 1. Dense search via FAISS IndexFlatIP (cosine similarity on unit vectors)
        query_vec = normalize_vectors(self._embedder.embed([query_text]), self._embedder.dimension)
        scores_raw, ids_raw = self._faiss_index.search(
            np.ascontiguousarray(query_vec, dtype=np.float32),
            candidate_pool,
        )
        dense_scores: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        rank_counter = 1
        for score_val, idx_val in zip(scores_raw[0], ids_raw[0]):
            pos = int(idx_val)
            if pos < 0:
                continue
            dense_scores[pos] = float(score_val)
            dense_rank[pos] = rank_counter
            rank_counter += 1

        split_clause, split_params = _split_and_group_filter(
            allowed_splits=allowed_splits,
            exclude_leakage_group=exclude_leakage_group,
            table_alias="p.",
        )

        # 2. Lexical BM25 search via SQLite FTS5 with SQL-level split & LOGO leakage filtering
        bm25_rank: dict[int, int] = {}
        fts_query = _build_fts_query(query_text)
        if fts_query:
            rows = self._conn.execute(
                f"""
                SELECT p.vector_pos
                FROM precedents_fts
                JOIN precedents p ON p.vector_pos = precedents_fts.rowid
                WHERE precedents_fts MATCH ?
                  AND {split_clause}
                ORDER BY bm25(precedents_fts)
                LIMIT ?
                """,
                [fts_query, *split_params, candidate_pool],
            ).fetchall()
            for idx, row in enumerate(rows, start=1):
                bm25_rank[int(row["vector_pos"])] = idx

        # 3. Fetch metadata for all candidate positions with strict split + LOGO filtering
        candidate_positions = sorted(set(dense_rank) | set(bm25_rank))
        if not candidate_positions:
            return []

        pos_placeholders = ",".join("?" for _ in candidate_positions)
        plain_clause, plain_params = _split_and_group_filter(
            allowed_splits=allowed_splits,
            exclude_leakage_group=exclude_leakage_group,
            table_alias="",
        )
        meta_rows = self._conn.execute(
            f"""
            SELECT vector_pos, precedent_id, sample_id, split, leakage_group,
                   registrable_domain, label, title, summary
            FROM precedents
            WHERE vector_pos IN ({pos_placeholders})
              AND {plain_clause}
            """,
            [*candidate_positions, *plain_params],
        ).fetchall()

        # 4. Reciprocal Rank Fusion (RRF, k=60) combining dense + BM25
        rrf_k = 60.0
        matches: list[PrecedentMatch] = []
        for row in meta_rows:
            pos = int(row["vector_pos"])
            rrf = 0.0
            if pos in dense_rank:
                rrf += 1.0 / (rrf_k + dense_rank[pos])
            if pos in bm25_rank:
                rrf += 1.0 / (rrf_k + bm25_rank[pos])
            matches.append(
                PrecedentMatch(
                    precedent_id=str(row["precedent_id"]),
                    sample_id=str(row["sample_id"]),
                    label=int(row["label"]),
                    registrable_domain=str(row["registrable_domain"]),
                    title=str(row["title"]),
                    split=str(row["split"]),
                    leakage_group=str(row["leakage_group"]),
                    rrf_score=rrf,
                    dense_score=dense_scores.get(pos, 0.0),
                    bm25_rank=bm25_rank.get(pos),
                    summary=str(row["summary"]),
                )
            )

        matches.sort(key=lambda m: (m.rrf_score, m.dense_score, m.precedent_id), reverse=True)
        return matches[:top_k]


def audit_zero_leakage(
    store_dir: Path | str,
    eval_records: Sequence[Mapping[str, Any]],
) -> LeakageAuditReport:
    """Audit that an Evidence Store contains train rows only and zero overlap with eval records."""
    db_path = Path(store_dir) / "precedents.sqlite"
    if not db_path.exists():
        raise FileNotFoundError(f"missing precedents.sqlite in {store_dir}")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT sample_id, split, leakage_group, registrable_domain FROM precedents"
        ).fetchall()
    finally:
        conn.close()

    indexed_samples: set[str] = set()
    indexed_splits: set[str] = set()
    indexed_groups: set[str] = set()
    indexed_domains: set[str] = set()
    non_train_rows = 0

    for sample_id, split, leakage_group, domain in rows:
        indexed_samples.add(str(sample_id))
        split_str = str(split)
        indexed_splits.add(split_str)
        if split_str != "train":
            non_train_rows += 1
        indexed_groups.add(str(leakage_group))
        if domain:
            indexed_domains.add(str(domain).lower())

    eval_samples = {str(r["sample_id"]) for r in eval_records if r.get("sample_id")}
    eval_groups = {
        str(r.get("leakage_group") or r.get("group") or "")
        for r in eval_records
        if (r.get("leakage_group") or r.get("group"))
    }
    eval_domains: set[str] = set()
    for row in eval_records:
        dom = row.get("registrable_domain")
        if not dom and isinstance(row.get("dom_card"), DistilledDomCard):
            dom = row["dom_card"].registrable_domain
        elif not dom and isinstance(row.get("dom_card"), Mapping):
            dom = row["dom_card"].get("registrable_domain")
        if dom:
            eval_domains.add(str(dom).lower())

    sample_overlap = len(indexed_samples & eval_samples)
    domain_overlap = len(indexed_domains & eval_domains)
    group_overlap = len(indexed_groups & eval_groups)
    passed = non_train_rows == 0 and sample_overlap == 0 and domain_overlap == 0 and group_overlap == 0

    details = (
        "zero leakage verified"
        if passed
        else (
            f"leakage detected: non_train={non_train_rows}, sample_overlap={sample_overlap}, "
            f"domain_overlap={domain_overlap}, group_overlap={group_overlap}"
        )
    )
    return LeakageAuditReport(
        passed=passed,
        indexed_splits=tuple(sorted(indexed_splits)),
        sample_id_overlap=sample_overlap,
        domain_overlap=domain_overlap,
        leakage_group_overlap=group_overlap,
        non_train_rows=non_train_rows,
        details=details,
    )


def _require_faiss():
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - optional rag extra
        raise RuntimeError("optional dependency 'faiss-cpu' is required; install phishme[rag]") from exc
    return faiss


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_and_group_filter(
    *,
    allowed_splits: tuple[str, ...],
    exclude_leakage_group: str | None,
    table_alias: str,
) -> tuple[str, list[Any]]:
    placeholders = ",".join("?" for _ in allowed_splits)
    clause = f"{table_alias}split IN ({placeholders})"
    params: list[Any] = list(allowed_splits)
    if exclude_leakage_group:
        clause += f" AND {table_alias}leakage_group != ?"
        params.append(exclude_leakage_group)
    return clause, params


def _build_fts_query(text: str) -> str:
    tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(text.lower())))[:24]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def _compact_summary(card: DistilledDomCard) -> str:
    pieces = []
    if card.title:
        pieces.append(f"title={card.title[:80]}")
    if card.headings:
        pieces.append(f"h1={card.headings[0][:60]}")
    if card.form_action_domains:
        pieces.append(f"form_to={card.form_action_domains[0]}")
    if card.structural_flags.get("has_password_field"):
        pieces.append("password_form")
    if card.visible_text:
        pieces.append(card.visible_text[:100])
    return "; ".join(pieces) if pieces else card.url_host
