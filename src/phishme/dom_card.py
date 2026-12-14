from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from lxml import etree
from lxml import html as lxml_html

from phishme.data import registrable_domain
from phishme.features import _html_features_with_status, url_numeric_features

DOM_CARD_SCHEMA = "phishme-dom-card-v1"
MAX_VISIBLE_WORDS = 200
MAX_HEADINGS = 8
MAX_HEADING_CHARS = 160
MAX_TITLE_CHARS = 240
MAX_META_CHARS = 320
MAX_PATH_CHARS = 256
MAX_DOMAINS = 12
MAX_QUERY_KEYS = 20
MAX_INPUT_TYPES = 12
MAX_TEXT_CHARS = 2048

UNTRUSTED_START = "[[[UNTRUSTED_PAGE_DATA]]]"
UNTRUSTED_END = "[[[END_UNTRUSTED_PAGE_DATA]]]"

STRUCTURAL_FLAG_KEYS = (
    "is_https",
    "is_domain_ip",
    "subdomain_count",
    "has_password_field",
    "has_hidden_fields",
    "external_form_submit",
    "iframe_count",
    "external_ref_count",
    "self_ref_count",
)

# Optional numeric Page Profile: the Linear Baseline's engineered URL + HTML features that are not already
# carried by STRUCTURAL_FLAG_KEYS. Values are counts, 0/1 booleans, or ratios in [0, 1]; no page text.
PAGE_PROFILE_URL_KEYS = (
    "url_length",
    "domain_length",
    "tld_length",
    "digit_count",
    "digit_ratio",
    "special_ratio",
    "obfuscated_count",
    "query_count",
    "equals_count",
    "ampersand_count",
)
PAGE_PROFILE_HTML_KEYS = (
    "html_line_count",
    "largest_line_length",
    "image_count",
    "css_count",
    "javascript_count",
    "empty_ref_count",
    "has_title",
    "has_favicon",
    "is_responsive",
    "has_description",
    "has_social",
    "has_submit_button",
    "mentions_bank",
    "mentions_pay",
    "mentions_crypto",
    "has_copyright",
)
PAGE_PROFILE_KEYS = PAGE_PROFILE_URL_KEYS + PAGE_PROFILE_HTML_KEYS
PAGE_PROFILE_RATIO_KEYS = frozenset({"digit_ratio", "special_ratio"})
_PAGE_PROFILE_MAX_VALUE = 10_000_000

_OPTIONAL_DICT_KEYS = frozenset({"page_profile"})
_REQUIRED_DICT_KEYS = frozenset(
    {
        "schema",
        "url_scheme",
        "url_host",
        "registrable_domain",
        "url_path",
        "query_keys",
        "title",
        "meta_description",
        "canonical_domain",
        "favicon_domain",
        "form_action_domains",
        "input_types",
        "headings",
        "external_link_domains",
        "visible_text",
        "structural_flags",
    }
)
_ALLOWED_DICT_KEYS = _REQUIRED_DICT_KEYS | _OPTIONAL_DICT_KEYS

_UNSAFE_KEYS = frozenset({"__proto__", "constructor", "prototype"})
_HTML_PARSER = lxml_html.HTMLParser(recover=True, remove_comments=True, no_network=True)
_WHITESPACE_RE = re.compile(r"\s+")
_HIDDEN_STYLE_RE = re.compile(
    r"(?:"
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|opacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$)"
    r"|font-size\s*:\s*0(?:px|em|rem|%)?(?:\s*;|\s*$)"
    r"|text-indent\s*:\s*-\d{3,}px"
    r"|clip-path\s*:\s*inset\(\s*100%\s*\)"
    r")",
    re.IGNORECASE,
)
_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head", "textarea"})
_OTP_HINT_RE = re.compile(r"(?:otp|one[-_ ]?time|totp|2fa|mfa|passcode|verification[-_ ]?code)", re.IGNORECASE)
_EMPTY_REF_PREFIXES = ("javascript:", "mailto:", "tel:", "data:", "about:", "#")


@dataclass(frozen=True)
class DistilledDomCard:
    """Bounded, deterministic Page Snapshot summary consumed by RAG and SLM detectors."""

    schema: str
    url_scheme: str
    url_host: str
    registrable_domain: str
    url_path: str
    query_keys: tuple[str, ...]
    title: str
    meta_description: str
    canonical_domain: str
    favicon_domain: str
    form_action_domains: tuple[str, ...]
    input_types: tuple[str, ...]
    headings: tuple[str, ...]
    external_link_domains: tuple[str, ...]
    visible_text: str
    structural_flags: dict[str, int]
    page_profile: dict[str, float] | None = None

    def with_page_profile(self, profile: Mapping[str, Any] | None) -> DistilledDomCard:
        """Return a copy carrying a validated Page Profile (or none)."""
        return replace(self, page_profile=None if profile is None else _validate_page_profile(profile))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "url_scheme": self.url_scheme,
            "url_host": self.url_host,
            "registrable_domain": self.registrable_domain,
            "url_path": self.url_path,
            "query_keys": list(self.query_keys),
            "title": self.title,
            "meta_description": self.meta_description,
            "canonical_domain": self.canonical_domain,
            "favicon_domain": self.favicon_domain,
            "form_action_domains": list(self.form_action_domains),
            "input_types": list(self.input_types),
            "headings": list(self.headings),
            "external_link_domains": list(self.external_link_domains),
            "visible_text": self.visible_text,
            "structural_flags": {k: int(self.structural_flags.get(k, 0)) for k in STRUCTURAL_FLAG_KEYS},
        }
        if self.page_profile is not None:
            payload["page_profile"] = {k: self.page_profile[k] for k in PAGE_PROFILE_KEYS}
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DistilledDomCard:
        if not isinstance(payload, Mapping):
            raise TypeError("Distilled DOM Card payload must be a mapping")
        keys = set(payload.keys())
        unsafe = keys & _UNSAFE_KEYS
        if unsafe:
            raise ValueError(f"unsafe keys in Distilled DOM Card: {sorted(unsafe)}")
        extra = keys - _ALLOWED_DICT_KEYS
        if extra:
            raise ValueError(f"unexpected keys in Distilled DOM Card: {sorted(extra)}")
        missing = _REQUIRED_DICT_KEYS - keys
        if missing:
            raise ValueError(f"missing keys in Distilled DOM Card: {sorted(missing)}")

        schema = _require_text(payload["schema"], 64, "schema")
        if schema != DOM_CARD_SCHEMA:
            raise ValueError(f"unsupported Distilled DOM Card schema: {schema!r}")

        scheme = _require_text(payload["url_scheme"], 16, "url_scheme").lower()
        if scheme not in ("", "http", "https"):
            raise ValueError(f"unsupported URL scheme: {scheme!r}")

        flags_raw = payload["structural_flags"]
        if not isinstance(flags_raw, Mapping):
            raise TypeError("structural_flags must be a mapping")
        flag_keys = set(flags_raw.keys())
        if flag_keys != set(STRUCTURAL_FLAG_KEYS):
            raise ValueError("structural_flags keys do not match contract")
        flags: dict[str, int] = {}
        for key in STRUCTURAL_FLAG_KEYS:
            value = flags_raw[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"structural flag {key!r} must be a finite non-negative integer")
            int_val = int(value)
            if int_val < 0:
                raise ValueError(f"structural flag {key!r} must be non-negative")
            flags[key] = int_val

        return cls(
            schema=schema,
            url_scheme=scheme,
            url_host=_sanitize_text(_require_text(payload["url_host"], 255, "url_host")).lower(),
            registrable_domain=_sanitize_text(
                _require_text(payload["registrable_domain"], 255, "registrable_domain")
            ).lower(),
            url_path=_sanitize_text(_require_text(payload["url_path"], MAX_PATH_CHARS, "url_path")),
            query_keys=_require_str_tuple(payload["query_keys"], MAX_QUERY_KEYS, 64, "query_keys"),
            title=_sanitize_text(_require_text(payload["title"], MAX_TITLE_CHARS, "title")),
            meta_description=_sanitize_text(
                _require_text(payload["meta_description"], MAX_META_CHARS, "meta_description")
            ),
            canonical_domain=_sanitize_text(
                _require_text(payload["canonical_domain"], 255, "canonical_domain")
            ).lower(),
            favicon_domain=_sanitize_text(
                _require_text(payload["favicon_domain"], 255, "favicon_domain")
            ).lower(),
            form_action_domains=_require_str_tuple(
                payload["form_action_domains"], MAX_DOMAINS, 255, "form_action_domains", lower=True
            ),
            input_types=_require_str_tuple(
                payload["input_types"], MAX_INPUT_TYPES, 32, "input_types", lower=True
            ),
            headings=_require_str_tuple(payload["headings"], MAX_HEADINGS, MAX_HEADING_CHARS, "headings"),
            external_link_domains=_require_str_tuple(
                payload["external_link_domains"], MAX_DOMAINS, 255, "external_link_domains", lower=True
            ),
            visible_text=_cap_words(
                _sanitize_text(_require_text(payload["visible_text"], MAX_TEXT_CHARS, "visible_text")),
                MAX_VISIBLE_WORDS,
            ),
            structural_flags=flags,
            page_profile=(
                _validate_page_profile(payload["page_profile"]) if payload.get("page_profile") is not None else None
            ),
        )

    def to_retrieval_text(self) -> str:
        """Compact, delimiter-free representation for BM25 and dense embedding indexing."""
        parts = [
            f"host: {self.url_host}",
            f"domain: {self.registrable_domain}",
            f"path: {self.url_path}",
        ]
        if self.query_keys:
            parts.append("query_keys: " + " ".join(self.query_keys))
        if self.title:
            parts.append(f"title: {self.title}")
        if self.meta_description:
            parts.append(f"meta: {self.meta_description}")
        if self.canonical_domain:
            parts.append(f"canonical_domain: {self.canonical_domain}")
        if self.favicon_domain:
            parts.append(f"favicon_domain: {self.favicon_domain}")
        if self.form_action_domains:
            parts.append("form_action_domains: " + " ".join(self.form_action_domains))
        if self.input_types:
            parts.append("inputs: " + " ".join(self.input_types))
        if self.headings:
            parts.append("headings: " + " | ".join(self.headings))
        if self.external_link_domains:
            parts.append("external_links: " + " ".join(self.external_link_domains))
        if self.visible_text:
            parts.append(f"text: {self.visible_text}")
        return "\n".join(parts)

    def to_prompt_text(
        self,
        *,
        max_visible_words: int = MAX_VISIBLE_WORDS,
        max_visible_chars: int = MAX_TEXT_CHARS,
        max_headings: int = MAX_HEADINGS,
        max_link_domains: int = MAX_DOMAINS,
        include_meta_description: bool = True,
    ) -> str:
        """Render the bounded card inside explicit untrusted-data delimiters.

        The keyword limits only shrink the free-text fields; every structural signal is always rendered,
        so a token budget can be met without losing the features the verdict depends on.
        """
        flags_str = ", ".join(f"{k}={int(self.structural_flags.get(k, 0))}" for k in STRUCTURAL_FLAG_KEYS)
        visible = _cap_words(self.visible_text, max_visible_words)[: max(0, max_visible_chars)].strip()
        headings = self.headings[: max(0, max_headings)]
        link_domains = self.external_link_domains[: max(0, max_link_domains)]
        meta = self.meta_description if include_meta_description else ""
        lines = [
            UNTRUSTED_START,
            f"scheme: {self.url_scheme or 'unknown'}",
            f"host: {self.url_host}",
            f"registrable_domain: {self.registrable_domain}",
            f"path: {self.url_path or '/'}",
            f"query_keys: {', '.join(self.query_keys) if self.query_keys else 'none'}",
            f"title: {self.title or 'none'}",
            f"meta_description: {meta or 'none'}",
            f"canonical_domain: {self.canonical_domain or 'none'}",
            f"favicon_domain: {self.favicon_domain or 'none'}",
            f"form_action_domains: {', '.join(self.form_action_domains) if self.form_action_domains else 'none'}",
            f"input_types: {', '.join(self.input_types) if self.input_types else 'none'}",
            f"headings: {' | '.join(headings) if headings else 'none'}",
            f"external_link_domains: {', '.join(link_domains) if link_domains else 'none'}",
            f"structural_flags: {flags_str}",
            f"page_profile: {self._page_profile_text()}",
            f"visible_text: {visible or 'none'}",
            UNTRUSTED_END,
        ]
        return "\n".join(lines)

    def _page_profile_text(self) -> str:
        if self.page_profile is None:
            return "unavailable"
        parts = []
        for key in PAGE_PROFILE_KEYS:
            value = self.page_profile[key]
            parts.append(f"{key}={value:.2f}" if key in PAGE_PROFILE_RATIO_KEYS else f"{key}={int(value)}")
        return ", ".join(parts)


def page_profile_from_features(features: Mapping[str, Any]) -> dict[str, float]:
    """Select and normalize the Page Profile from a V3 NUMERIC_FEATURES mapping (Linear Baseline features)."""
    missing = [key for key in PAGE_PROFILE_KEYS if key not in features]
    if missing:
        raise ValueError(f"feature mapping is missing Page Profile keys: {missing}")
    profile: dict[str, float] = {}
    for key in PAGE_PROFILE_KEYS:
        raw = float(features[key])
        if not math.isfinite(raw) or raw < 0.0:
            raise ValueError(f"Page Profile feature {key!r} must be finite and non-negative")
        if key in PAGE_PROFILE_RATIO_KEYS:
            profile[key] = round(min(raw, 1.0), 4)
        else:
            profile[key] = float(min(round(raw), _PAGE_PROFILE_MAX_VALUE))
    return profile


def _validate_page_profile(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise TypeError("page_profile must be a mapping")
    keys = set(raw.keys())
    if keys & _UNSAFE_KEYS:
        raise ValueError("unsafe keys in page_profile")
    if keys != set(PAGE_PROFILE_KEYS):
        raise ValueError("page_profile keys do not match contract")
    for key in PAGE_PROFILE_KEYS:
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"page_profile value {key!r} must be a number")
        if not math.isfinite(value) or value < 0 or value > _PAGE_PROFILE_MAX_VALUE:
            raise ValueError(f"page_profile value {key!r} is out of range")
        if key in PAGE_PROFILE_RATIO_KEYS and value > 1.0:
            raise ValueError(f"page_profile ratio {key!r} must be in [0, 1]")
    return page_profile_from_features(raw)


def extract_dom_card(
    url: str,
    html: str,
    *,
    max_visible_words: int = MAX_VISIBLE_WORDS,
) -> DistilledDomCard:
    """Deterministically extract a sanitized DistilledDomCard from a URL and HTML string."""
    raw_url = "" if url is None else str(url).strip()
    parsed = urlsplit(raw_url if "://" in raw_url else ("//" + raw_url if raw_url else ""))
    scheme = parsed.scheme.lower() if parsed.scheme.lower() in ("http", "https") else ""
    host = (parsed.hostname or "").lower()[:255]
    reg_domain = registrable_domain(raw_url) if host else ""
    path = _sanitize_text(parsed.path or "/")[:MAX_PATH_CHARS]

    query_keys_list: list[str] = []
    seen_keys: set[str] = set()
    for key, _val in parse_qsl(parsed.query, keep_blank_values=True):
        clean_key = _sanitize_text(key)[:64]
        if clean_key and clean_key not in seen_keys:
            seen_keys.add(clean_key)
            query_keys_list.append(clean_key)
            if len(query_keys_list) >= MAX_QUERY_KEYS:
                break

    raw_html = "" if html is None else str(html)
    url_feats = url_numeric_features(raw_url)
    title_from_v3, v3_feats, status = _html_features_with_status(raw_url, raw_html)
    title = _sanitize_text(title_from_v3)[:MAX_TITLE_CHARS]

    meta_description = ""
    canonical_domain = ""
    favicon_domain = ""
    form_action_domains: list[str] = []
    input_types: list[str] = []
    headings: list[str] = []
    external_link_domains: list[str] = []
    visible_text = ""

    if status == "ok" and raw_html.strip():
        try:
            document = lxml_html.fromstring(raw_html, parser=_HTML_PARSER)
        except (etree.ParserError, TypeError, ValueError):
            document = None

        if document is not None:
            meta_description = _extract_meta_description(document)[:MAX_META_CHARS]
            canonical_domain = _extract_link_domain(document, frozenset({"canonical"}), host)
            favicon_domain = _extract_link_domain(
                document, frozenset({"icon", "shortcut", "apple-touch-icon"}), host
            )
            form_action_domains = _extract_form_action_domains(document, reg_domain)
            input_types = _extract_input_types(document)
            headings = _extract_visible_headings(document)
            external_link_domains = _extract_external_link_domains(document, reg_domain)
            visible_text = _cap_words(_extract_sanitized_visible_text(document), max_visible_words)

    flags = {
        "is_https": int(url_feats["is_https"] > 0),
        "is_domain_ip": int(url_feats["is_domain_ip"] > 0),
        "subdomain_count": int(max(0, round(url_feats["subdomain_count"]))),
        "has_password_field": int(v3_feats["has_password_field"] > 0),
        "has_hidden_fields": int(v3_feats["has_hidden_fields"] > 0),
        "external_form_submit": int(v3_feats["external_form_submit"] > 0),
        "iframe_count": int(max(0, round(v3_feats["iframe_count"]))),
        "external_ref_count": int(max(0, round(v3_feats["external_ref_count"]))),
        "self_ref_count": int(max(0, round(v3_feats["self_ref_count"]))),
    }

    return DistilledDomCard(
        schema=DOM_CARD_SCHEMA,
        url_scheme=scheme,
        url_host=host,
        registrable_domain=reg_domain,
        url_path=path,
        query_keys=tuple(query_keys_list),
        title=title,
        meta_description=meta_description,
        canonical_domain=canonical_domain,
        favicon_domain=favicon_domain,
        form_action_domains=tuple(form_action_domains),
        input_types=tuple(input_types),
        headings=tuple(headings),
        external_link_domains=tuple(external_link_domains),
        visible_text=visible_text,
        structural_flags=flags,
        page_profile=page_profile_from_features(v3_feats),
    )


def _is_hidden_element(element: etree._Element) -> bool:
    if element.get("hidden") is not None:
        return True
    aria_hidden = (element.get("aria-hidden") or "").strip().lower()
    if aria_hidden == "true":
        return True
    style = element.get("style") or ""
    if style and _HIDDEN_STYLE_RE.search(style):
        return True
    tag = _tag_name(element)
    return tag == "input" and (element.get("type") or "").strip().lower() == "hidden"


def _tag_name(element: etree._Element) -> str:
    tag = element.tag
    if not isinstance(tag, str):
        return ""
    return tag.lower()


def _extract_meta_description(document: etree._Element) -> str:
    for meta in document.xpath("//meta"):
        name = (meta.get("name") or meta.get("property") or "").strip().lower()
        if name in ("description", "og:description"):
            content = _sanitize_text(meta.get("content") or "")
            if content:
                return content
    return ""


def _extract_link_domain(
    document: etree._Element,
    rel_tokens: frozenset[str],
    base_host: str,
) -> str:
    for link in document.xpath("//link[@href]"):
        rels = {token.strip().lower() for token in (link.get("rel") or "").split()}
        if rels & rel_tokens:
            domain = _ref_registrable_domain(link.get("href") or "", base_host)
            if domain:
                return domain
    return ""


def _extract_form_action_domains(document: etree._Element, base_reg_domain: str) -> list[str]:
    domains: list[str] = []
    seen: set[str] = set()
    for form in document.xpath("//form[@action]"):
        action = (form.get("action") or "").strip()
        domain = _ref_registrable_domain(action, "")
        if domain and domain not in seen:
            seen.add(domain)
            domains.append(domain)
            if len(domains) >= MAX_DOMAINS:
                break
        elif (
            action
            and not _is_empty_ref(action)
            and "://" not in action
            and not action.startswith("//")
            and base_reg_domain
            and base_reg_domain not in seen
        ):
            seen.add(base_reg_domain)
            domains.append(base_reg_domain)
    return domains


def _extract_input_types(document: etree._Element) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for inp in document.xpath("//input"):
        raw_type = (inp.get("type") or "text").strip().lower()
        if not raw_type or len(raw_type) > 32:
            raw_type = "text"
        hint_blob = " ".join(
            [
                inp.get("autocomplete") or "",
                inp.get("name") or "",
                inp.get("id") or "",
                inp.get("placeholder") or "",
            ]
        )
        effective_type = "otp" if raw_type in ("text", "tel", "number") and _OTP_HINT_RE.search(hint_blob) else raw_type
        if effective_type not in seen:
            seen.add(effective_type)
            found.append(effective_type)
            if len(found) >= MAX_INPUT_TYPES:
                break
    return found


def _extract_visible_headings(document: etree._Element) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()
    body_roots = document.xpath("//body")
    roots = body_roots if body_roots else [document]

    def walk(node: etree._Element) -> None:
        if len(headings) >= MAX_HEADINGS:
            return
        tag = _tag_name(node)
        if tag in _SKIP_TAGS or _is_hidden_element(node):
            return
        if tag in ("h1", "h2"):
            text = _sanitize_text(_collect_visible_node_text(node))[:MAX_HEADING_CHARS]
            if text and text not in seen:
                seen.add(text)
                headings.append(text)
            return
        for child in node:
            walk(child)

    for root in roots:
        walk(root)
    return headings


def _extract_external_link_domains(document: etree._Element, base_reg_domain: str) -> list[str]:
    domains: list[str] = []
    seen: set[str] = set()
    for anchor in document.xpath("//a[@href]"):
        href = (anchor.get("href") or "").strip()
        if _is_empty_ref(href):
            continue
        if "://" not in href and not href.startswith("//"):
            continue
        domain = _ref_registrable_domain(href, "")
        if domain and domain != base_reg_domain and domain not in seen:
            seen.add(domain)
            domains.append(domain)
            if len(domains) >= MAX_DOMAINS:
                break
    return domains


def _extract_sanitized_visible_text(document: etree._Element) -> str:
    body_roots = document.xpath("//body")
    roots = body_roots if body_roots else [document]
    chunks: list[str] = []
    for root in roots:
        text = _collect_visible_node_text(root)
        if text:
            chunks.append(text)
    return _sanitize_text(" ".join(chunks))[:MAX_TEXT_CHARS]


def _collect_visible_node_text(node: etree._Element) -> str:
    parts: list[str] = []

    def walk(element: etree._Element) -> None:
        tag = _tag_name(element)
        if tag in _SKIP_TAGS or _is_hidden_element(element):
            return
        if element.text and tag != "input":
            parts.append(element.text)
        for child in element:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(node)
    return " ".join(parts)


def _is_empty_ref(ref: str) -> bool:
    lowered = ref.strip().lower()
    return not lowered or any(lowered.startswith(prefix) for prefix in _EMPTY_REF_PREFIXES)


def _ref_registrable_domain(ref: str, base_host: str) -> str:
    cleaned = ref.strip()
    if _is_empty_ref(cleaned):
        return ""
    if "://" in cleaned or cleaned.startswith("//"):
        host = (urlsplit(cleaned).hostname or "").lower()
        return registrable_domain(cleaned) if host else ""
    if base_host:
        return registrable_domain(f"https://{base_host}")
    return ""


def _sanitize_text(text: str) -> str:
    cleaned = text.replace("\x00", " ")
    cleaned = cleaned.replace(UNTRUSTED_START, "[REDACTED_DELIMITER]")
    cleaned = cleaned.replace(UNTRUSTED_END, "[REDACTED_DELIMITER]")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _cap_words(text: str, max_words: int) -> str:
    if max_words <= 0 or not text:
        return ""
    words = text.split(" ")
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def _require_text(value: Any, max_len: int, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if len(value) > max_len:
        raise ValueError(f"{field} exceeds maximum length {max_len}")
    return value


def _require_str_tuple(
    value: Any,
    max_items: int,
    max_item_len: int,
    field: str,
    *,
    lower: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field} must be a list of strings")
    if len(value) > max_items:
        raise ValueError(f"{field} exceeds maximum item count {max_items}")
    out: list[str] = []
    for item in value:
        text = _sanitize_text(_require_text(item, max_item_len, field))
        if lower:
            text = text.lower()
        out.append(text)
    return tuple(out)
