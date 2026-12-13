import { validateDomCard } from "./dom-card.js";

export const DEFAULT_V4_ENDPOINT = "http://127.0.0.1:8765";
export const DETECTOR_MODES = Object.freeze(["rag_ft", "closed_book_ft", "base_rag", "linear_baseline"]);

const LOOPBACK_HOSTS = new Set(["127.0.0.1"]);

export function isLoopbackEndpoint(rawUrl) {
  try {
    const parsed = new URL(String(rawUrl || "").trim());
    return parsed.protocol === "http:" && LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase());
  } catch {
    return false;
  }
}

export function canonicalCacheKey(url, mode) {
  try {
    const parsed = new URL(String(url));
    const path = parsed.pathname === "/" ? "" : parsed.pathname.replace(/\/+$/, "");
    return `v4cache:${mode}:${parsed.protocol}//${parsed.host.toLowerCase()}${path}`;
  } catch {
    return `v4cache:${mode}:${String(url)}`;
  }
}

export function createV4Client({
  endpoint = DEFAULT_V4_ENDPOINT,
  token = "",
  fetchImpl = globalThis.fetch,
  timeoutMs = 5000,
} = {}) {
  const normalizedEndpoint = String(endpoint || DEFAULT_V4_ENDPOINT).replace(/\/+$/, "");
  if (!isLoopbackEndpoint(normalizedEndpoint)) {
    throw new Error("V4 local service must use a loopback endpoint (http://127.0.0.1)");
  }

  return Object.freeze({
    endpoint: normalizedEndpoint,
    async health() {
      const response = await timedFetch(fetchImpl, `${normalizedEndpoint}/health`, {
        method: "GET",
      }, timeoutMs);
      if (!response.ok) throw new Error(`local V4 health check failed (${response.status})`);
      return response.json();
    },
    async analyze({ card, mode = "rag_ft", bearerToken = token }) {
      if (!DETECTOR_MODES.includes(mode)) throw new Error(`unsupported detector mode: ${mode}`);
      const activeToken = String(bearerToken || "").trim();
      if (!activeToken) throw new Error("local V4 bearer token is not configured");
      const validatedCard = validateDomCard(card);
      const response = await timedFetch(
        fetchImpl,
        `${normalizedEndpoint}/v1/analyze`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${activeToken}`,
          },
          body: JSON.stringify({ mode, dom_card: validatedCard }),
        },
        timeoutMs,
      );
      if (!response.ok) {
        throw new Error(`local V4 service returned HTTP ${response.status}`);
      }
      const data = await response.json();
      if (!data || typeof data !== "object" || data.verdict?.schema !== "phishme-verdict-v4") {
        throw new Error("invalid V4 verdict response schema");
      }
      return data;
    },
  });
}

export function createV4ScanCoordinator({
  v4Client,
  linearScan,
  getSettings,
  getCached,
  setCached,
  isActiveTab,
  now = () => new Date().toISOString(),
}) {
  return Object.freeze({
    async scan({ tabId, url, card, trigger = "auto" }) {
      const settings = {
        mode: "rag_ft",
        autoScanV4: true,
        token: "",
        ...(await getSettings()),
      };
      const mode = DETECTOR_MODES.includes(settings.mode) ? settings.mode : "rag_ft";

      // Linear Baseline mode, manual-only auto-trigger, or background tab -> run fast Linear Baseline only
      if (mode === "linear_baseline") {
        const linear = await linearScan();
        return annotateLinearResult(linear, null);
      }
      if (trigger === "auto" && (!settings.autoScanV4 || !(await isActiveTab(tabId)))) {
        const linear = await linearScan();
        return annotateLinearResult(linear, null);
      }

      const cacheKey = canonicalCacheKey(url, mode);
      if (trigger === "auto") {
        const hit = await getCached(cacheKey);
        if (hit && canonicalCacheKey(hit.url, mode) === cacheKey) {
          return Object.freeze({ ...hit, url, cached: true });
        }
      }

      if (!settings.token) {
        const linear = await linearScan();
        return annotateLinearResult(linear, "Linear Baseline (local V4 token not configured)");
      }

      try {
        const response = await v4Client.analyze({ card, mode, bearerToken: settings.token });
        const result = verdictToExtensionResult(response.verdict, url, now());
        await setCached(cacheKey, result);
        return result;
      } catch {
        const linear = await linearScan();
        return annotateLinearResult(linear, "Linear Baseline (local V4 service offline)");
      }
    },
  });
}

function annotateLinearResult(linear, fallbackNotice) {
  return Object.freeze({
    ...linear,
    detectorMode: "linear_baseline",
    rationale: null,
    evidenceCitations: Object.freeze([]),
    fallbackNotice,
    cached: false,
  });
}

function verdictToExtensionResult(verdict, url, scannedAt) {
  const status =
    verdict.band === "phishing"
      ? "possible-phishing"
      : verdict.band === "suspicious"
        ? "suspicious"
        : "no-signal";
  return Object.freeze({
    schema: "phishme-extension-result-v2",
    status,
    label: verdict.label,
    band: verdict.band,
    displayLabel: String(verdict.display_label || ""),
    probability: verdict.score,
    threshold: null,
    url,
    scannedAt,
    detectorMode: verdict.detector_mode,
    rationale: String(verdict.rationale || "").slice(0, 600),
    evidenceCitations: Object.freeze(Array.isArray(verdict.evidence_citations) ? [...verdict.evidence_citations] : []),
    domSignals: Object.freeze(Array.isArray(verdict.dom_signals) ? [...verdict.dom_signals] : []),
    model: Object.freeze({
      dataset: "phishme-v4",
      variant: verdict.detector_mode,
      modelId: verdict.model_id,
    }),
    fallbackNotice: null,
    cached: false,
    error: null,
  });
}

async function timedFetch(fetchImpl, url, init, timeoutMs) {
  if (typeof fetchImpl !== "function") throw new Error("fetch implementation unavailable");
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    return await fetchImpl(url, controller ? { ...init, signal: controller.signal } : init);
  } finally {
    if (timer) clearTimeout(timer);
  }
}
