from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import numpy as np

from phishme.data import registrable_domain
from phishme.dom_card import DistilledDomCard
from phishme.rag.embedder import Embedder, normalize_vectors

BRAND_REGISTRY_SCHEMA = "phishme-brand-registry-v1"
_BRAND_ID_RE = re.compile(r"^brand:[a-z0-9][a-z0-9_-]{1,62}$")
_DOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{2,})+$")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CONFUSABLE_MAP = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"})
# Single-word registry aliases that are also ordinary words ("Free shipping", "Target audience",
# "Apple pie"). A title using one is a weak brand claim that needs corroboration to count as impersonation.
# Multi-word aliases ("apple id", "chase bank") stay strong claims.
_AMBIGUOUS_ALIASES = frozenset(
    {
        "ally", "apple", "booking", "box", "chase", "delta", "discord", "free", "grab", "ing", "kraken",
        "ledger", "nab", "notion", "orange", "origin", "slack", "square", "steam", "stripe", "target", "ups",
        "visa", "wise", "zoom",
    }
)
# Brand stems this short only count in a host as a whole hyphen part; 5-letter stems as a part prefix;
# only longer stems as a substring ("purchase" must not match "chase", "freelancer" must not match "free").
_SHORT_STEM_MAX_LEN = 4
_SUBSTRING_STEM_MIN_LEN = 6
_DENSE_BRAND_MIN_SIMILARITY = 0.6
# Typosquat edit distance is only meaningful for longer stems; "apple"~"ample" is one edit apart.
_TYPOSQUAT_STEM_MIN_LEN = 6
# Generic words that phishing and benign hosts share; never a brand stem, never compared as a typosquat.
_GENERIC_HOST_WORDS = frozenset(
    {
        "account", "accounts", "app", "apps", "auth", "bank", "banking", "billing", "cloud", "help",
        "home", "id", "info", "login", "mail", "member", "members", "mobile", "my", "online", "pay",
        "payment", "portal", "secure", "security", "service", "services", "shop", "signin", "store",
        "support", "update", "verify", "wallet", "web", "www",
    }
)


@dataclass(frozen=True)
class BrandProfile:
    """Canonical verified brand entry in the offline Brand Registry."""

    brand_id: str
    name: str
    category: str
    official_domains: tuple[str, ...]
    aliases: tuple[str, ...]
    login_patterns: tuple[str, ...]
    identity_cues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand_id": self.brand_id,
            "name": self.name,
            "category": self.category,
            "official_domains": list(self.official_domains),
            "aliases": list(self.aliases),
            "login_patterns": list(self.login_patterns),
            "identity_cues": list(self.identity_cues),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BrandProfile:
        brand_id = str(payload.get("brand_id", "")).strip().lower()
        name = str(payload.get("name", "")).strip()
        category = str(payload.get("category", "general")).strip().lower()
        official_domains = tuple(
            sorted({str(d).strip().lower() for d in payload.get("official_domains", []) if str(d).strip()})
        )
        aliases = tuple(
            dict.fromkeys(str(a).strip().lower() for a in payload.get("aliases", []) if str(a).strip())
        )
        login_patterns = tuple(
            dict.fromkeys(str(p).strip().lower() for p in payload.get("login_patterns", []) if str(p).strip())
        )
        identity_cues = tuple(
            dict.fromkeys(str(c).strip().lower() for c in payload.get("identity_cues", []) if str(c).strip())
        )
        if not _BRAND_ID_RE.match(brand_id):
            raise ValueError(f"invalid brand_id: {brand_id!r}")
        if not name:
            raise ValueError(f"brand {brand_id!r} must have a non-empty name")
        if not official_domains:
            raise ValueError(f"brand {brand_id!r} must declare at least one official domain")
        for domain in official_domains:
            if not _DOMAIN_RE.match(domain):
                raise ValueError(f"brand {brand_id!r} has invalid official domain: {domain!r}")
        return cls(
            brand_id=brand_id,
            name=name,
            category=category,
            official_domains=official_domains,
            aliases=aliases,
            login_patterns=login_patterns,
            identity_cues=identity_cues,
        )

    def to_embedding_text(self) -> str:
        return " ".join(
            [
                self.name,
                self.category,
                " ".join(self.aliases),
                " ".join(self.official_domains),
                " ".join(self.identity_cues),
            ]
        )


BrandRelation = Literal["official_owner", "impersonation_candidate", "semantic_neighbor"]


@dataclass(frozen=True)
class BrandMatch:
    """Single Brand Registry retrieval match with deterministic ownership semantics."""

    brand_id: str
    brand_name: str
    category: str
    relation: BrandRelation
    domain_mismatch: bool
    score: float
    matched_signals: tuple[str, ...]
    official_domains: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand_id": self.brand_id,
            "brand_name": self.brand_name,
            "category": self.category,
            "relation": self.relation,
            "domain_mismatch": self.domain_mismatch,
            "score": round(float(self.score), 4),
            "matched_signals": list(self.matched_signals),
            "official_domains": list(self.official_domains),
        }


class BrandRegistry:
    """Offline versioned Brand Registry supporting exact, lexical, typosquat, and dense matching."""

    def __init__(self, profiles: Sequence[BrandProfile], *, sha256: str | None = None) -> None:
        self._profiles: tuple[BrandProfile, ...] = tuple(profiles)
        self._by_id: dict[str, BrandProfile] = {}
        self._domain_to_brand: dict[str, BrandProfile] = {}
        for profile in self._profiles:
            if profile.brand_id in self._by_id:
                raise ValueError(f"duplicate brand_id: {profile.brand_id!r}")
            self._by_id[profile.brand_id] = profile
            for domain in profile.official_domains:
                if domain in self._domain_to_brand and self._domain_to_brand[domain].brand_id != profile.brand_id:
                    raise ValueError(
                        f"official domain {domain!r} claimed by both "
                        f"{self._domain_to_brand[domain].brand_id!r} and {profile.brand_id!r}"
                    )
                self._domain_to_brand[domain] = profile
        self._sha256 = sha256 or self._compute_sha256()
        self._dense_cache_key: str | None = None
        self._dense_matrix: np.ndarray | None = None

    @property
    def profiles(self) -> tuple[BrandProfile, ...]:
        return self._profiles

    @property
    def sha256(self) -> str:
        return self._sha256

    def get(self, brand_id: str) -> BrandProfile | None:
        return self._by_id.get(brand_id)

    def lookup_official_domain(self, registrable_domain: str) -> BrandProfile | None:
        return self._domain_to_brand.get(registrable_domain.strip().lower())

    @classmethod
    def load_default(cls) -> BrandRegistry:
        data_file = resources.files("phishme.rag").joinpath("data/brand_registry.json")
        raw_bytes = data_file.read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        return cls._from_payload(payload, sha256=hashlib.sha256(raw_bytes).hexdigest())

    @classmethod
    def from_json(cls, path: Path | str) -> BrandRegistry:
        raw_bytes = Path(path).read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        return cls._from_payload(payload, sha256=hashlib.sha256(raw_bytes).hexdigest())

    @classmethod
    def _from_payload(cls, payload: Mapping[str, Any], *, sha256: str | None = None) -> BrandRegistry:
        if not isinstance(payload, Mapping):
            raise TypeError("brand registry JSON root must be an object")
        if payload.get("schema") != BRAND_REGISTRY_SCHEMA:
            raise ValueError(f"unsupported brand registry schema: {payload.get('schema')!r}")
        raw_brands = payload.get("brands")
        if not isinstance(raw_brands, list) or not raw_brands:
            raise ValueError("brand registry must contain a non-empty 'brands' list")
        profiles = [BrandProfile.from_dict(item) for item in raw_brands]
        return cls(profiles, sha256=sha256)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": BRAND_REGISTRY_SCHEMA,
            "brands": [p.to_dict() for p in sorted(self._profiles, key=lambda item: item.brand_id)],
        }

    def save_json(self, path: Path | str) -> str:
        raw = json.dumps(self.to_payload(), indent=2, ensure_ascii=False) + "\n"
        encoded = raw.encode("utf-8")
        Path(path).write_bytes(encoded)
        return hashlib.sha256(encoded).hexdigest()

    def with_profile(self, profile: BrandProfile) -> BrandRegistry:
        updated = [p for p in self._profiles if p.brand_id != profile.brand_id]
        updated.append(profile)
        return BrandRegistry(sorted(updated, key=lambda p: p.brand_id))

    def validate(self) -> dict[str, Any]:
        categories: dict[str, int] = {}
        domain_count = 0
        for profile in self._profiles:
            categories[profile.category] = categories.get(profile.category, 0) + 1
            domain_count += len(profile.official_domains)
        return {
            "schema": BRAND_REGISTRY_SCHEMA,
            "valid": True,
            "brand_count": len(self._profiles),
            "official_domain_count": domain_count,
            "categories": dict(sorted(categories.items())),
            "sha256": self._sha256,
        }

    def match(
        self,
        card: DistilledDomCard,
        *,
        top_k: int = 3,
        embedder: Embedder | None = None,
    ) -> list[BrandMatch]:
        if top_k <= 0:
            return []

        reg_domain = card.registrable_domain.lower()
        host = card.url_host.lower()
        host_labels = [lbl for lbl in host.split(".") if lbl]
        host_skeletons = [_normalize_confusable(lbl) for lbl in host_labels]

        has_credential_capture = bool(
            card.structural_flags.get("has_password_field")
            or card.structural_flags.get("external_form_submit")
            or "otp" in card.input_types
        )

        title_blob = f"{card.title} {' '.join(card.headings)} {card.meta_description}".lower()
        full_text_blob = f"{title_blob} {card.visible_text}".lower()
        text_tokens = set(_WORD_TOKEN_RE.findall(full_text_blob))
        title_tokens = set(_WORD_TOKEN_RE.findall(title_blob))
        ref_domains = {
            d.lower()
            for d in (
                card.canonical_domain,
                card.favicon_domain,
                *card.external_link_domains,
                *card.form_action_domains,
            )
            if d
        }

        matches_by_id: dict[str, BrandMatch] = {}

        owner = self.lookup_official_domain(reg_domain) if reg_domain else None
        if owner is not None:
            matches_by_id[owner.brand_id] = BrandMatch(
                brand_id=owner.brand_id,
                brand_name=owner.name,
                category=owner.category,
                relation="official_owner",
                domain_mismatch=False,
                score=1.0,
                matched_signals=(f"exact_official_domain:{reg_domain}",),
                official_domains=owner.official_domains,
            )

        for profile in self._profiles:
            if owner is not None and profile.brand_id == owner.brand_id:
                continue

            signals: list[str] = []
            score = 0.0

            # 1. Typosquatting or embedded brand token in host
            domain_signal = _check_host_typosquat(profile, host_labels, host_skeletons)
            if domain_signal is not None:
                signals.append(domain_signal)
                score += 0.65

            # 2. Brand alias / name claimed in title or headings
            alias_in_title = _find_alias_hit(profile, title_blob, title_tokens)
            if alias_in_title is not None:
                signals.append(f"title_claim:{alias_in_title}")
                score += 0.55
            else:
                alias_in_text = _find_alias_hit(profile, full_text_blob, text_tokens)
                if alias_in_text is not None:
                    signals.append(f"text_claim:{alias_in_text}")
                    score += 0.35

            # 3. Canonical / favicon / external references point to brand's official domain
            linked_official = sorted(ref_domains & set(profile.official_domains))
            if linked_official:
                signals.append(f"references_official_domain:{linked_official[0]}")
                score += 0.30

            # 4. Identity cues in visible text
            cue_hits = [cue for cue in profile.identity_cues if cue in full_text_blob]
            if cue_hits:
                signals.append(f"identity_cue:{cue_hits[0]}")
                score += min(0.25, 0.12 * len(cue_hits))

            # Impersonation needs the page to claim the brand's identity: the brand in its host, or an
            # unambiguous brand name in its title/headings. Mentions, outbound links, and cues alone are
            # normal on benign pages ("Pay with PayPal", "Follow us on Facebook") and only corroborate.
            strong_title_claim = alias_in_title is not None and not _is_ambiguous_alias(alias_in_title)
            weak_claim = alias_in_title is not None or alias_in_text is not None
            claims_identity = domain_signal is not None or strong_title_claim
            corroborated_weak_claim = weak_claim and has_credential_capture and bool(cue_hits or linked_official)
            if claims_identity or corroborated_weak_claim:
                matches_by_id[profile.brand_id] = BrandMatch(
                    brand_id=profile.brand_id,
                    brand_name=profile.name,
                    category=profile.category,
                    relation="impersonation_candidate",
                    domain_mismatch=True,
                    score=min(0.99, score),
                    matched_signals=tuple(signals),
                    official_domains=profile.official_domains,
                )

        # Optional dense similarity fallback when fewer than top_k lexical/exact matches exist
        if embedder is not None and len(matches_by_id) < top_k and self._profiles:
            dense_matrix = self._ensure_dense_matrix(embedder)
            query_vec = normalize_vectors(embedder.embed([card.to_retrieval_text()]), embedder.dimension)[0]
            sims = dense_matrix @ query_vec
            order = np.argsort(-sims)
            for idx in order[: top_k * 2]:
                sim_val = float(sims[int(idx)])
                if sim_val < _DENSE_BRAND_MIN_SIMILARITY:
                    break
                profile = self._profiles[int(idx)]
                if profile.brand_id in matches_by_id:
                    continue
                is_owner = reg_domain in profile.official_domains
                matches_by_id[profile.brand_id] = BrandMatch(
                    brand_id=profile.brand_id,
                    brand_name=profile.name,
                    category=profile.category,
                    relation="official_owner" if is_owner else "semantic_neighbor",
                    domain_mismatch=not is_owner,
                    score=round(sim_val * 0.5, 4),
                    matched_signals=(f"dense_similarity:{sim_val:.2f}",),
                    official_domains=profile.official_domains,
                )
                if len(matches_by_id) >= top_k:
                    break

        ranked = sorted(
            matches_by_id.values(),
            key=lambda m: (m.relation == "official_owner", m.score, m.brand_id),
            reverse=True,
        )
        return ranked[:top_k]

    def _ensure_dense_matrix(self, embedder: Embedder) -> np.ndarray:
        cache_key = f"{embedder.model_id}:{embedder.dimension}"
        if self._dense_matrix is None or self._dense_cache_key != cache_key:
            texts = [p.to_embedding_text() for p in self._profiles]
            self._dense_matrix = normalize_vectors(embedder.embed(texts), embedder.dimension)
            self._dense_cache_key = cache_key
        return self._dense_matrix

    def _compute_sha256(self) -> str:
        raw = json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _normalize_confusable(text: str) -> str:
    return text.lower().translate(_CONFUSABLE_MAP).replace("rn", "m").replace("vv", "w")


def _check_host_typosquat(
    profile: BrandProfile,
    host_labels: list[str],
    host_skeletons: list[str],
) -> str | None:
    for stem in _profile_host_stems(profile):
        stem_skel = _normalize_confusable(stem)
        for label, skel in zip(host_labels, host_skeletons):
            if len(label) < 4:
                continue
            all_parts = [part for part in skel.split("-") if part]
            if _host_part_contains_stem(skel, all_parts, stem_skel):
                return f"host_contains_brand:{label}->{stem}"
            if len(stem_skel) < _TYPOSQUAT_STEM_MIN_LEN:
                continue
            parts = [part for part in all_parts if len(part) >= 4 and part not in _GENERIC_HOST_WORDS]
            max_edits = 2 if len(stem_skel) >= 8 else 1
            for part in parts:
                if abs(len(part) - len(stem_skel)) <= max_edits:
                    dist = _bounded_levenshtein(part, stem_skel, max_dist=max_edits)
                    if 1 <= dist <= max_edits:
                        return f"host_typosquat:{label}~{stem}(d={dist})"
    return None


@lru_cache(maxsize=1024)
def _profile_host_stems(profile: BrandProfile) -> tuple[str, ...]:
    """Brand stems to look for in hosts: each official domain's registrable label plus compact aliases."""
    stems: set[str] = set()
    for domain in profile.official_domains:
        # "accounts.google.com" contributes "google", not the generic first label "accounts".
        label = registrable_domain(domain).split(".")[0]
        if len(label) >= 4 and label not in _GENERIC_HOST_WORDS:
            stems.add(label)
    for alias in profile.aliases:
        compact = re.sub(r"[^a-z0-9]", "", alias)
        if len(compact) >= 4 and compact not in _GENERIC_HOST_WORDS:
            stems.add(compact)
    return tuple(sorted(stems))


def _host_part_contains_stem(label_skeleton: str, parts: list[str], stem_skeleton: str) -> bool:
    if len(stem_skeleton) >= _SUBSTRING_STEM_MIN_LEN:
        return stem_skeleton in label_skeleton
    if len(stem_skeleton) <= _SHORT_STEM_MAX_LEN:
        # Very short stems ("free", "grab", "citi") must be a whole label or hyphen part.
        return stem_skeleton in parts
    return any(part.startswith(stem_skeleton) for part in parts)


def _is_ambiguous_alias(alias: str) -> bool:
    return alias.strip().lower() in _AMBIGUOUS_ALIASES


def _find_alias_hit(profile: BrandProfile, blob: str, tokens: set[str]) -> str | None:
    names = (profile.name.lower(), *profile.aliases)
    for alias in names:
        clean = alias.strip().lower()
        if len(clean) < 3:
            continue
        if " " in clean:
            if clean in blob:
                return clean
        elif clean in tokens:
            return clean
    return None


def _bounded_levenshtein(left: str, right: str, *, max_dist: int) -> int:
    if left == right:
        return 0
    if abs(len(left) - len(right)) > max_dist:
        return max_dist + 1
    prev = list(range(len(right) + 1))
    for i, ch_l in enumerate(left, start=1):
        curr = [i] + [0] * len(right)
        row_min = i
        for j, ch_r in enumerate(right, start=1):
            cost = 0 if ch_l == ch_r else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            row_min = min(row_min, val)
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]
