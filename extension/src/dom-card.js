export const DOM_CARD_SCHEMA = "phishme-dom-card-v1";
export const UNTRUSTED_START = "[[[UNTRUSTED_PAGE_DATA]]]";
export const UNTRUSTED_END = "[[[END_UNTRUSTED_PAGE_DATA]]]";

const MAX_VISIBLE_WORDS = 200;
const MAX_HEADINGS = 8;
const MAX_HEADING_CHARS = 160;
const MAX_TITLE_CHARS = 240;
const MAX_META_CHARS = 320;
const MAX_PATH_CHARS = 256;
const MAX_DOMAINS = 12;
const MAX_QUERY_KEYS = 20;
const MAX_INPUT_TYPES = 12;
const MAX_TEXT_CHARS = 2048;

export const STRUCTURAL_FLAG_KEYS = Object.freeze([
  "is_https",
  "is_domain_ip",
  "subdomain_count",
  "has_password_field",
  "has_hidden_fields",
  "external_form_submit",
  "iframe_count",
  "external_ref_count",
  "self_ref_count",
]);

// Optional numeric Page Profile (mirrors PAGE_PROFILE_KEYS in src/phishme/dom_card.py): the Linear
// Baseline's URL + HTML features that structural_flags does not already carry. Counts, 0/1 flags, ratios.
export const PAGE_PROFILE_URL_KEYS = Object.freeze([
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
]);
export const PAGE_PROFILE_HTML_KEYS = Object.freeze([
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
]);
export const PAGE_PROFILE_KEYS = Object.freeze([...PAGE_PROFILE_URL_KEYS, ...PAGE_PROFILE_HTML_KEYS]);
const PAGE_PROFILE_RATIO_KEYS = new Set(["digit_ratio", "special_ratio"]);
const PAGE_PROFILE_MAX_VALUE = 10_000_000;
const OPTIONAL_CARD_KEYS = new Set(["page_profile"]);

const ALLOWED_CARD_KEYS = new Set([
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
]);

const UNSAFE_KEYS = new Set(["__proto__", "constructor", "prototype"]);
const SKIP_TAGS = new Set(["script", "style", "noscript", "template", "svg", "head", "textarea"]);
const HIDDEN_STYLE_RE =
  /(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$)|font-size\s*:\s*0(?:px|em|rem|%)?(?:\s*;|\s*$)|text-indent\s*:\s*-\d{3,}px|clip-path\s*:\s*inset\(\s*100%\s*\))/i;
const OTP_HINT_RE = /(?:otp|one[-_ ]?time|totp|2fa|mfa|passcode|verification[-_ ]?code)/i;
const EMPTY_REF_PREFIXES = ["javascript:", "mailto:", "tel:", "data:", "about:", "#"];
const MULTI_SUFFIX_SET = new Set([
  "ac.th", "ac.uk", "co.jp", "co.kr", "co.nz", "co.th", "co.uk", "co.za",
  "com.au", "com.br", "com.cn", "com.mx", "com.pl", "com.sa", "com.sg", "com.tr",
  "edu.au", "go.th", "gov.au", "gov.uk", "ltd.uk", "me.uk", "ne.jp", "net.au",
  "net.nz", "or.jp", "or.th", "org.nz", "org.uk",
]);
const SINGLE_SUFFIX_SET = new Set([
  "ai", "app", "au", "biz", "br", "cn", "co", "com", "dev", "edu", "gov",
  "info", "int", "io", "jp", "kr", "mil", "mx", "net", "nz", "org", "pl",
  "sa", "sg", "th", "tr", "uk", "us", "za",
]);

export function extractDomCardFromDocument(documentRef, href, domFeatures = {}, urlFeatures = undefined) {
  const rawUrl = String(href || "").trim();
  let parsed = null;
  try {
    parsed = new URL(rawUrl);
  } catch {
    parsed = null;
  }

  const scheme = parsed && (parsed.protocol === "http:" || parsed.protocol === "https:")
    ? parsed.protocol.slice(0, -1)
    : "";
  const host = (parsed?.hostname || "").toLowerCase().slice(0, 255);
  const regDomain = host ? registrableDomainForHost(host) : "";
  const urlPath = sanitizeText(parsed?.pathname || "/").slice(0, MAX_PATH_CHARS);

  const queryKeys = [];
  const seenKeys = new Set();
  if (parsed) {
    for (const [key] of parsed.searchParams.entries()) {
      const clean = sanitizeText(key).slice(0, 64);
      if (clean && !seenKeys.has(clean)) {
        seenKeys.add(clean);
        queryKeys.push(clean);
        if (queryKeys.length >= MAX_QUERY_KEYS) break;
      }
    }
  }

  const title = sanitizeText(String(documentRef?.title ?? "")).slice(0, MAX_TITLE_CHARS);
  const metaDescription = extractMetaDescription(documentRef).slice(0, MAX_META_CHARS);
  const canonicalDomain = extractLinkDomain(documentRef, new Set(["canonical"]), host);
  const faviconDomain = extractLinkDomain(
    documentRef,
    new Set(["icon", "shortcut", "apple-touch-icon"]),
    host,
  );
  const formActionDomains = extractFormActionDomains(documentRef, regDomain);
  const inputTypes = extractInputTypes(documentRef);
  const headings = extractVisibleHeadings(documentRef);
  const externalLinkDomains = extractExternalLinkDomains(documentRef, regDomain);
  const visibleText = capWords(extractVisibleText(documentRef), MAX_VISIBLE_WORDS);

  const isIp = isIpHost(host) ? 1 : 0;
  const subCount = host && !isIp ? subdomainCountForHost(host) : 0;

  const structuralFlags = {
    is_https: scheme === "https" ? 1 : 0,
    is_domain_ip: isIp,
    subdomain_count: subCount,
    has_password_field: Number(domFeatures.has_password_field || 0) > 0 || inputTypes.includes("password") ? 1 : 0,
    has_hidden_fields: Number(domFeatures.has_hidden_fields || 0) > 0 || inputTypes.includes("hidden") ? 1 : 0,
    external_form_submit:
      Number(domFeatures.external_form_submit || 0) > 0 ||
      formActionDomains.some((d) => d && d !== regDomain)
        ? 1
        : 0,
    iframe_count: Math.max(0, Math.round(Number(domFeatures.iframe_count || 0))),
    external_ref_count: Math.max(0, Math.round(Number(domFeatures.external_ref_count || 0))),
    self_ref_count: Math.max(0, Math.round(Number(domFeatures.self_ref_count || 0))),
  };

  const card = {
    schema: DOM_CARD_SCHEMA,
    url_scheme: scheme,
    url_host: host,
    registrable_domain: regDomain,
    url_path: urlPath,
    query_keys: Object.freeze(queryKeys),
    title,
    meta_description: metaDescription,
    canonical_domain: canonicalDomain,
    favicon_domain: faviconDomain,
    form_action_domains: Object.freeze(formActionDomains),
    input_types: Object.freeze(inputTypes),
    headings: Object.freeze(headings),
    external_link_domains: Object.freeze(externalLinkDomains),
    visible_text: visibleText,
    structural_flags: Object.freeze(structuralFlags),
  };
  const pageProfile = buildPageProfile(urlFeatures, domFeatures);
  if (pageProfile) card.page_profile = pageProfile;
  return Object.freeze(card);
}

// Returns null unless both the URL and DOM feature sets are present, so a partial profile is never sent.
export function buildPageProfile(urlFeatures, domFeatures) {
  if (!urlFeatures || typeof urlFeatures !== "object" || !domFeatures || typeof domFeatures !== "object") {
    return null;
  }
  const profile = {};
  for (const key of PAGE_PROFILE_KEYS) {
    const source = PAGE_PROFILE_URL_KEYS.includes(key) ? urlFeatures : domFeatures;
    const raw = Number(source[key]);
    if (!Object.hasOwn(source, key) || !Number.isFinite(raw) || raw < 0) return null;
    profile[key] = PAGE_PROFILE_RATIO_KEYS.has(key)
      ? Math.round(Math.min(raw, 1) * 10000) / 10000
      : Math.min(Math.round(raw), PAGE_PROFILE_MAX_VALUE);
  }
  return Object.freeze(profile);
}

export function validateDomCard(card) {
  if (card === null || typeof card !== "object" || Array.isArray(card)) {
    throw new TypeError("Distilled DOM Card must be an object");
  }
  const keys = Object.keys(card);
  for (const key of keys) {
    if (UNSAFE_KEYS.has(key)) throw new Error(`unsafe key in Distilled DOM Card: ${key}`);
    if (!ALLOWED_CARD_KEYS.has(key) && !OPTIONAL_CARD_KEYS.has(key)) {
      throw new Error(`unexpected key in Distilled DOM Card: ${key}`);
    }
  }
  for (const required of ALLOWED_CARD_KEYS) {
    if (!Object.hasOwn(card, required)) throw new Error(`missing key in Distilled DOM Card: ${required}`);
  }
  if (card.schema !== DOM_CARD_SCHEMA) throw new Error("unsupported Distilled DOM Card schema");
  if (!["", "http", "https"].includes(card.url_scheme)) throw new Error("unsupported URL scheme");
  if (card.structural_flags === null || typeof card.structural_flags !== "object") {
    throw new TypeError("structural_flags must be an object");
  }
  for (const flagKey of STRUCTURAL_FLAG_KEYS) {
    const val = card.structural_flags[flagKey];
    if (typeof val !== "number" || !Number.isFinite(val) || val < 0) {
      throw new Error(`invalid structural flag: ${flagKey}`);
    }
  }
  if (Object.hasOwn(card, "page_profile")) validatePageProfile(card.page_profile);
  return card;
}

function validatePageProfile(profile) {
  if (profile === null || typeof profile !== "object" || Array.isArray(profile)) {
    throw new TypeError("page_profile must be an object");
  }
  const keys = Object.keys(profile);
  if (keys.length !== PAGE_PROFILE_KEYS.length || !PAGE_PROFILE_KEYS.every((k) => Object.hasOwn(profile, k))) {
    throw new Error("page_profile keys do not match contract");
  }
  for (const key of PAGE_PROFILE_KEYS) {
    const val = profile[key];
    const limit = PAGE_PROFILE_RATIO_KEYS.has(key) ? 1 : PAGE_PROFILE_MAX_VALUE;
    if (typeof val !== "number" || !Number.isFinite(val) || val < 0 || val > limit) {
      throw new Error(`invalid page_profile value: ${key}`);
    }
  }
}

function isHiddenElement(el) {
  if (!el || typeof el.getAttribute !== "function") return false;
  if (typeof el.hasAttribute === "function" && el.hasAttribute("hidden")) return true;
  const aria = String(el.getAttribute("aria-hidden") || "").trim().toLowerCase();
  if (aria === "true") return true;
  const style = String(el.getAttribute("style") || "");
  if (style && HIDDEN_STYLE_RE.test(style)) return true;
  const tag = String(el.tagName || "").toLowerCase();
  if (tag === "input" && String(el.getAttribute("type") || "").trim().toLowerCase() === "hidden") {
    return true;
  }
  return false;
}

function queryElements(doc, selector) {
  if (!doc || typeof doc.querySelectorAll !== "function") return [];
  return Array.from(doc.querySelectorAll(selector));
}

function extractMetaDescription(doc) {
  for (const meta of queryElements(doc, "meta")) {
    const name = String(meta.getAttribute?.("name") || meta.getAttribute?.("property") || "").trim().toLowerCase();
    if (name === "description" || name === "og:description") {
      const content = sanitizeText(String(meta.getAttribute?.("content") || ""));
      if (content) return content;
    }
  }
  return "";
}

function extractLinkDomain(doc, relTokens, baseHost) {
  for (const link of queryElements(doc, "link")) {
    const href = String(link.getAttribute?.("href") || "").trim();
    if (!href) continue;
    const rels = String(link.getAttribute?.("rel") || "").toLowerCase().split(/\s+/).filter(Boolean);
    if (rels.some((r) => relTokens.has(r))) {
      const dom = refRegistrableDomain(href, baseHost);
      if (dom) return dom;
    }
  }
  return "";
}

function extractFormActionDomains(doc, baseRegDomain) {
  const domains = [];
  const seen = new Set();
  for (const form of queryElements(doc, "form")) {
    const action = String(form.getAttribute?.("action") || "").trim();
    if (!action || isEmptyRef(action)) continue;
    const dom = refRegistrableDomain(action, "");
    const resolved = dom || (!action.includes("://") && !action.startsWith("//") ? baseRegDomain : "");
    if (resolved && !seen.has(resolved)) {
      seen.add(resolved);
      domains.push(resolved);
      if (domains.length >= MAX_DOMAINS) break;
    }
  }
  return domains;
}

function extractInputTypes(doc) {
  const types = [];
  const seen = new Set();
  for (const inp of queryElements(doc, "input")) {
    let rawType = String(inp.getAttribute?.("type") || "text").trim().toLowerCase();
    if (!rawType || rawType.length > 32) rawType = "text";
    const hints = [
      inp.getAttribute?.("autocomplete") || "",
      inp.getAttribute?.("name") || "",
      inp.getAttribute?.("id") || "",
      inp.getAttribute?.("placeholder") || "",
    ].join(" ");
    const effective =
      (rawType === "text" || rawType === "tel" || rawType === "number") && OTP_HINT_RE.test(hints)
        ? "otp"
        : rawType;
    if (!seen.has(effective)) {
      seen.add(effective);
      types.push(effective);
      if (types.length >= MAX_INPUT_TYPES) break;
    }
  }
  return types;
}

function extractVisibleHeadings(doc) {
  const root = doc?.body || doc?.documentElement;
  if (!root) return [];
  const headings = [];
  const seen = new Set();

  const walk = (node) => {
    if (!node || headings.length >= MAX_HEADINGS) return;
    const tag = String(node.tagName || "").toLowerCase();
    if (SKIP_TAGS.has(tag) || isHiddenElement(node)) return;
    if (tag === "h1" || tag === "h2") {
      const text = sanitizeText(collectVisibleText(node)).slice(0, MAX_HEADING_CHARS);
      if (text && !seen.has(text)) {
        seen.add(text);
        headings.push(text);
      }
      return;
    }
    for (const child of node.children ?? []) walk(child);
  };
  walk(root);
  return headings;
}

function extractExternalLinkDomains(doc, baseRegDomain) {
  const domains = [];
  const seen = new Set();
  for (const anchor of queryElements(doc, "a")) {
    const href = String(anchor.getAttribute?.("href") || "").trim();
    if (isEmptyRef(href) || (!href.includes("://") && !href.startsWith("//"))) continue;
    const dom = refRegistrableDomain(href, "");
    if (dom && dom !== baseRegDomain && !seen.has(dom)) {
      seen.add(dom);
      domains.push(dom);
      if (domains.length >= MAX_DOMAINS) break;
    }
  }
  return domains;
}

function extractVisibleText(doc) {
  const root = doc?.body || doc?.documentElement;
  if (!root) return "";
  return sanitizeText(collectVisibleText(root)).slice(0, MAX_TEXT_CHARS);
}

function collectVisibleText(node) {
  const parts = [];
  const walk = (el) => {
    if (!el) return;
    if (el.nodeType === 3) {
      if (el.nodeValue) parts.push(String(el.nodeValue));
      return;
    }
    const tag = String(el.tagName || "").toLowerCase();
    if (SKIP_TAGS.has(tag) || tag === "input" || isHiddenElement(el)) return;
    const childNodes = el.childNodes ?? el.children ?? [];
    for (const child of childNodes) walk(child);
  };
  walk(node);
  return parts.join(" ");
}

function isEmptyRef(ref) {
  const lowered = String(ref || "").trim().toLowerCase();
  return !lowered || EMPTY_REF_PREFIXES.some((p) => lowered.startsWith(p));
}

function refRegistrableDomain(ref, baseHost) {
  const cleaned = String(ref || "").trim();
  if (isEmptyRef(cleaned)) return "";
  if (cleaned.includes("://") || cleaned.startsWith("//")) {
    try {
      const parsed = new URL(cleaned.startsWith("//") ? `https:${cleaned}` : cleaned);
      return parsed.hostname ? registrableDomainForHost(parsed.hostname.toLowerCase()) : "";
    } catch {
      return "";
    }
  }
  return baseHost ? registrableDomainForHost(baseHost.toLowerCase()) : "";
}

function registrableDomainForHost(host) {
  if (!host || isIpHost(host)) return host;
  const labels = host.split(".").filter(Boolean);
  if (labels.length <= 2) return labels.join(".");
  const lastTwo = `${labels.at(-2)}.${labels.at(-1)}`;
  if (MULTI_SUFFIX_SET.has(lastTwo) && labels.length >= 3) {
    return `${labels.at(-3)}.${lastTwo}`;
  }
  if (SINGLE_SUFFIX_SET.has(labels.at(-1))) {
    return lastTwo;
  }
  return host;
}

function subdomainCountForHost(host) {
  const labels = host.split(".").filter(Boolean);
  if (labels.length <= 1) return 0;
  const lastTwo = `${labels.at(-2)}.${labels.at(-1)}`;
  if (MULTI_SUFFIX_SET.has(lastTwo) && labels.length >= 3) {
    return Math.max(0, labels.length - 3);
  }
  if (SINGLE_SUFFIX_SET.has(labels.at(-1))) {
    return Math.max(0, labels.length - 2);
  }
  return Math.max(0, labels.length - 1);
}

function isIpHost(host) {
  return /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) || host.includes(":");
}

function sanitizeText(value) {
  return String(value || "")
    .replace(/\0/g, " ")
    .replaceAll(UNTRUSTED_START, "[REDACTED_DELIMITER]")
    .replaceAll(UNTRUSTED_END, "[REDACTED_DELIMITER]")
    .replace(/\s+/g, " ")
    .trim();
}

function capWords(text, maxWords) {
  if (!text || maxWords <= 0) return "";
  const words = text.split(" ");
  return words.length <= maxWords ? text : words.slice(0, maxWords).join(" ");
}
