import { extractDomFeatures, urlNumericFeatures } from "../../web/scorer.js";
import { createPageRecord, shouldRenderWarning } from "./content-core.js";
import { extractDomCardFromDocument } from "./dom-card.js";
import { RESCAN_PAGE, SCAN_PAGE, SCAN_PAGE_V4 } from "./protocol.js";

const HOST_ATTRIBUTE = "data-phishme-warning-host";
const V4_AUTO_DEBOUNCE_MS = 350;
let inFlight;
let v4DebounceTimer;

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== RESCAN_PAGE) return false;
  const trigger = message?.trigger === "auto" ? "auto" : "manual";
  scanCurrentPage(trigger).then(sendResponse, () => sendResponse({ status: "unavailable" }));
  return true;
});

scanCurrentPage("auto").catch(() => removeWarning());

async function scanCurrentPage(trigger = "auto") {
  if (inFlight && trigger === "auto") return inFlight;
  inFlight = performScan(trigger).finally(() => {
    inFlight = undefined;
  });
  return inFlight;
}

async function performScan(trigger = "auto") {
  const record = createPageRecord({
    documentRef: document,
    href: location.href,
    extractFeatures: extractDomFeatures,
  });
  // Always run fast local Linear Baseline first for immediate feedback and fallback safety
  const linearResult = await chrome.runtime.sendMessage({ type: SCAN_PAGE, record });
  renderResult(linearResult);

  if (trigger === "auto") {
    scheduleDebouncedV4Scan(record);
    return linearResult;
  }
  return runV4Scan(record, "manual", linearResult);
}

function scheduleDebouncedV4Scan(record) {
  if (v4DebounceTimer) clearTimeout(v4DebounceTimer);
  const targetUrl = location.href;
  v4DebounceTimer = setTimeout(() => {
    v4DebounceTimer = undefined;
    if (location.href !== targetUrl) return;
    runV4Scan(record, "auto", null).catch(() => {});
  }, V4_AUTO_DEBOUNCE_MS);
}

async function runV4Scan(record, trigger, fallbackResult) {
  try {
    const domCard = extractDomCardFromDocument(
      document,
      location.href,
      record.dom,
      urlNumericFeatures(location.href),
    );
    const v4Result = await chrome.runtime.sendMessage({
      type: SCAN_PAGE_V4,
      record,
      domCard,
      trigger,
    });
    if (v4Result && v4Result.status && v4Result.url === location.href) {
      renderResult(v4Result);
      return v4Result;
    }
  } catch {
    // Local V4 coordinator unavailable; Linear Baseline result already rendered.
  }
  return fallbackResult;
}

function renderResult(result) {
  removeWarning();
  if (!shouldRenderWarning(result, location.href)) return;

  const host = document.createElement("div");
  host.setAttribute(HOST_ATTRIBUTE, "");
  for (const [property, value] of [
    ["all", "initial"],
    ["position", "fixed"],
    ["inset", "0 0 auto 0"],
    ["z-index", "2147483646"],
    ["display", "block"],
    ["pointer-events", "none"],
  ]) {
    host.style.setProperty(property, value, "important");
  }
  const shadow = host.attachShadow({ mode: "closed" });
  const style = document.createElement("style");
  style.textContent = `
    :host { all: initial; color-scheme: light; }
    .warning { pointer-events: auto; box-sizing: border-box; display: grid; grid-template-columns: auto 1fr auto;
      align-items: center; gap: 14px; width: min(780px, calc(100vw - 24px)); margin: 14px auto;
      border: 1px solid rgba(217, 45, 75, 0.32); border-left: 5px solid #d92d4b; border-radius: 14px;
      background: rgba(255, 245, 247, 0.94); -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px);
      color: #17191c; box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.85), 0 14px 32px -8px rgba(146, 21, 44, 0.24);
      padding: 14px 16px;
      font-family: "Plus Jakarta Sans", "Outfit", "Segoe UI Variable Display", system-ui, -apple-system, sans-serif;
      font-size: 13.5px; line-height: 1.45; }
    .mark { display: grid; place-items: center; width: 36px; height: 36px; border-radius: 11px;
      background: linear-gradient(135deg, #d92d4b 0%, #e07a12 100%); color: #ffffff;
      font-weight: 800; font-size: 18px; box-shadow: 0 4px 12px rgba(217, 45, 75, 0.28); }
    .head-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 3px; }
    h2 { margin: 0; color: #92152c; font: 800 15.5px/1.2 inherit; letter-spacing: -0.02em; }
    .pill { padding: 2px 8px; border-radius: 999px; background: #ffe0e6; color: #92152c;
      font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 11px; font-weight: 700; }
    p { margin: 0; color: #343b46; }
    .detail { margin-top: 4px; color: #6e7785; font-size: 11.5px; }
    button { min-width: 44px; min-height: 40px; border: 1px solid rgba(217, 45, 75, 0.28); border-radius: 10px;
      background: #ffffff; color: #92152c; padding: 8px 14px; font: 700 12.5px/1.2 inherit; cursor: pointer;
      transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), background-color 0.2s ease; }
    button:hover { background: #ffe8ec; transform: translateY(-1px); }
    button:active { transform: translateY(0) scale(0.98); }
    button:focus-visible { outline: 3px solid #1d6fe2; outline-offset: 2px; }
    @media (max-width: 560px) { .warning { grid-template-columns: auto 1fr; }
      button { grid-column: 1 / -1; width: 100%; } }
    @media (prefers-reduced-motion: reduce) { * { transition: none !important; scroll-behavior: auto !important; } }
  `;
  const warning = document.createElement("section");
  warning.className = "warning";
  warning.setAttribute("role", "alert");
  warning.setAttribute("aria-labelledby", "phishme-warning-title");

  const mark = document.createElement("span");
  mark.className = "mark";
  mark.setAttribute("aria-hidden", "true");
  mark.textContent = "!";

  const copy = document.createElement("div");
  const headRow = document.createElement("div");
  headRow.className = "head-row";
  const heading = document.createElement("h2");
  heading.id = "phishme-warning-title";
  heading.textContent = "Possible phishing page";
  headRow.append(heading);
  if (typeof result.probability === "number" && Number.isFinite(result.probability)) {
    const scorePill = document.createElement("span");
    scorePill.className = "pill";
    scorePill.textContent = `${Math.round(result.probability * 100)}% risk`;
    headRow.append(scorePill);
  }
  const body = document.createElement("p");
  body.textContent = result.rationale
    ? String(result.rationale).slice(0, 220)
    : "phishMe's experimental local model flagged this page. Avoid entering passwords or payment details until you verify the address.";
  const detail = document.createElement("p");
  detail.className = "detail";
  detail.textContent = "This warning can be wrong. Chrome's built-in protections remain important.";
  copy.append(headRow, body, detail);

  const dismiss = document.createElement("button");
  dismiss.type = "button";
  dismiss.setAttribute("data-phishme-dismiss", "");
  dismiss.textContent = "Dismiss warning";
  dismiss.addEventListener("click", () => host.remove());

  warning.append(mark, copy, dismiss);
  shadow.append(style, warning);
  (document.documentElement || document).append(host);
}

function removeWarning() {
  document.querySelector(`[${HOST_ATTRIBUTE}]`)?.remove();
}
