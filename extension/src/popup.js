import { GET_V4_SETTINGS, RESCAN_PAGE, SET_V4_SETTINGS, tabStateKey } from "./protocol.js";

const RING_CIRCUMFERENCE = 2 * Math.PI * 34;

const heading = document.querySelector("#status-heading");
const detail = document.querySelector("#status-detail");
const stateKicker = document.querySelector("#state-kicker");
const pageHost = document.querySelector("#page-host");
const enginePillLabel = document.querySelector("#engine-pill-label");
const gaugeWrap = document.querySelector("#gauge-wrap");
const ringProgress = document.querySelector("#ring-progress");
const gaugePercent = document.querySelector("#gauge-percent");
const standbyEmblem = document.querySelector("#standby-emblem");
const scanSkeleton = document.querySelector("#scan-skeleton");
const fallbackNotice = document.querySelector("#fallback-notice");
const fallbackNoticeText = document.querySelector("#fallback-notice-text");
const rationaleSection = document.querySelector("#rationale-section");
const cacheBadge = document.querySelector("#cache-badge");
const rationaleText = document.querySelector("#rationale-text");
const citationList = document.querySelector("#citation-list");
const scoreDetails = document.querySelector("#score-details");
const detectorValue = document.querySelector("#detector-value");
const scoreValue = document.querySelector("#score-value");
const thresholdRow = document.querySelector("#threshold-row");
const thresholdValue = document.querySelector("#threshold-value");
const modeSelect = document.querySelector("#mode-select");
const modeButtons = Array.from(document.querySelectorAll(".mode-chip"));
const autoScanToggle = document.querySelector("#auto-scan-toggle");
const tokenState = document.querySelector("#token-state");
const tokenInput = document.querySelector("#v4-token");
const settingsError = document.querySelector("#settings-error");
const saveSettingsBtn = document.querySelector("#save-settings");
const rescan = document.querySelector("#rescan");
const rescanStatus = document.querySelector("#rescan-status");
let activeTab;

const MODE_LABELS = Object.freeze({
  rag_ft: "Fine-Tuned RAG Detector (V4)",
  closed_book_ft: "Closed-Book Fine-Tuned Detector",
  base_rag: "Base-Model RAG Detector",
  linear_baseline: "Linear Baseline (V3)",
});

const ENGINE_SHORT_LABELS = Object.freeze({
  rag_ft: "Local V4 RAG",
  closed_book_ft: "Local V4 SLM",
  base_rag: "Base + RAG",
  linear_baseline: "On-Device Linear",
});

initialize().catch(() => renderUnavailable("This page cannot be scanned."));
rescan.addEventListener("click", rescanActiveTab);
modeSelect?.addEventListener("change", () => {
  syncModeChips(modeSelect.value);
  persistSettings({ mode: modeSelect.value }, true);
});
for (const btn of modeButtons) {
  btn.addEventListener("click", () => {
    const chosen = btn.dataset.mode;
    if (!chosen) return;
    if (modeSelect) modeSelect.value = chosen;
    syncModeChips(chosen);
    persistSettings({ mode: chosen }, true);
  });
}
autoScanToggle?.addEventListener("change", () =>
  persistSettings({ autoScanV4: Boolean(autoScanToggle.checked) }, false),
);
saveSettingsBtn?.addEventListener("click", () =>
  persistSettings({ token: tokenInput?.value || "" }, true),
);

async function initialize() {
  await loadSettings();
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  activeTab = tab;
  if (!isScannableTab(tab)) {
    renderPageHost(null);
    renderUnavailable("This page cannot be scanned. phishMe runs only on ordinary HTTP(S) pages.");
    return;
  }
  renderPageHost(tab.url);
  await renderStoredResult();
}

async function loadSettings() {
  try {
    const settings = await chrome.runtime.sendMessage({ type: GET_V4_SETTINGS });
    if (settings && typeof settings === "object") {
      if (modeSelect && settings.mode) {
        modeSelect.value = settings.mode;
        syncModeChips(settings.mode);
      }
      if (autoScanToggle && typeof settings.autoScanV4 === "boolean") {
        autoScanToggle.checked = settings.autoScanV4;
      }
      updateTokenIndicator(Boolean(settings.hasToken));
    }
  } catch {
    syncModeChips(modeSelect?.value || "rag_ft");
  }
}

function syncModeChips(activeMode) {
  for (const btn of modeButtons) {
    btn.setAttribute("aria-pressed", String(btn.dataset.mode === activeMode));
  }
}

function updateTokenIndicator(hasToken) {
  if (tokenState) {
    tokenState.textContent = hasToken ? "Linked" : "Not linked";
    tokenState.dataset.linked = String(Boolean(hasToken));
  }
  if (tokenInput) {
    tokenInput.value = "";
    tokenInput.placeholder = hasToken
      ? "Token saved (enter new to replace)"
      : "Paste token from v4-serve";
  }
}

async function persistSettings(patch, triggerRescan) {
  if (settingsError) settingsError.hidden = true;
  try {
    const updated = await chrome.runtime.sendMessage({ type: SET_V4_SETTINGS, settings: patch });
    if (updated?.error) {
      if (settingsError) {
        settingsError.textContent = updated.error;
        settingsError.hidden = false;
      }
      rescanStatus.textContent = updated.error;
      return;
    }
    if (typeof updated?.hasToken === "boolean") {
      updateTokenIndicator(updated.hasToken);
    }
    rescanStatus.textContent = "Settings saved.";
    if (triggerRescan && isScannableTab(activeTab)) {
      await rescanActiveTab();
    }
  } catch {
    rescanStatus.textContent = "Could not save settings.";
  }
}

async function renderStoredResult() {
  if (!isScannableTab(activeTab)) return;
  const key = tabStateKey(activeTab.id);
  const stored = await chrome.storage.session.get(key);
  const result = stored[key];
  if (!result || result.url !== activeTab.url) {
    renderUnavailable("This page has not been scanned yet.", true);
    return;
  }
  renderResult(result);
}

async function rescanActiveTab() {
  if (!isScannableTab(activeTab)) return;
  rescan.disabled = true;
  if (scanSkeleton) scanSkeleton.hidden = false;
  if (enginePillLabel) enginePillLabel.textContent = "Scanning";
  rescanStatus.textContent = "Scanning page…";
  try {
    const result = await chrome.tabs.sendMessage(activeTab.id, { type: RESCAN_PAGE });
    if (result?.url === activeTab.url) renderResult(result);
    else await renderStoredResult();
    rescanStatus.textContent = "Scan complete.";
  } catch {
    renderUnavailable("The page could not be scanned. Reload it and try again.", true);
    rescanStatus.textContent = "Scan unavailable.";
  } finally {
    if (scanSkeleton) scanSkeleton.hidden = true;
    rescan.disabled = false;
  }
}

function renderResult(result) {
  scoreDetails.hidden = true;
  rationaleSection.hidden = true;
  fallbackNotice.hidden = true;
  rescan.hidden = false;
  renderPageHost(result.url);

  if (result.status === "possible-phishing") {
    if (stateKicker) stateKicker.textContent = "Alert";
    heading.textContent = result.displayLabel || "Possible phishing";
    detail.textContent = "The experimental phishMe model detected a phishing signal. Verify the address before entering sensitive information.";
    document.body.dataset.state = "warning";
  } else if (result.status === "suspicious") {
    if (stateKicker) stateKicker.textContent = "Caution";
    heading.textContent = result.displayLabel || "Suspicious signal";
    detail.textContent = "The model detected moderate phishing indicators. Independently verify this site before signing in.";
    document.body.dataset.state = "suspicious";
  } else if (result.status === "no-signal") {
    if (stateKicker) stateKicker.textContent = "Clear";
    heading.textContent = result.displayLabel || "No phishing signal detected";
    detail.textContent = "The model did not cross its warning threshold. This does not prove the page is legitimate.";
    document.body.dataset.state = "clear";
  } else {
    renderUnavailable(result.error || "The scan is unavailable.", true);
    return;
  }

  renderGauge(result.probability);

  if (result.fallbackNotice) {
    if (fallbackNoticeText) fallbackNoticeText.textContent = result.fallbackNotice;
    fallbackNotice.hidden = false;
  }

  if (result.rationale) {
    rationaleText.textContent = result.rationale;
    if (cacheBadge) cacheBadge.hidden = !result.cached;
    citationList.replaceChildren();
    if (Array.isArray(result.evidenceCitations) && result.evidenceCitations.length > 0) {
      for (const cid of result.evidenceCitations) {
        const li = document.createElement("li");
        li.textContent = cid;
        li.dataset.kind = String(cid).startsWith("prec:") ? "precedent" : "brand";
        citationList.append(li);
      }
      citationList.hidden = false;
    } else {
      citationList.hidden = true;
    }
    rationaleSection.hidden = false;
  }

  const modeKey = result.detectorMode || "linear_baseline";
  detectorValue.textContent = MODE_LABELS[modeKey] || modeKey;
  if (enginePillLabel) enginePillLabel.textContent = ENGINE_SHORT_LABELS[modeKey] || "Local";
  scoreValue.textContent = formatPercent(result.probability);
  if (typeof result.threshold === "number") {
    thresholdValue.textContent = formatPercent(result.threshold);
    thresholdRow.hidden = false;
  } else {
    thresholdRow.hidden = true;
  }
  scoreDetails.hidden = false;
}

function renderGauge(probability) {
  const numeric = Number(probability);
  if (!Number.isFinite(numeric)) {
    hideGauge();
    return;
  }
  const clamped = Math.max(0, Math.min(1, numeric));
  const offset = RING_CIRCUMFERENCE * (1 - clamped);
  if (ringProgress) {
    ringProgress.setAttribute("stroke-dasharray", RING_CIRCUMFERENCE.toFixed(2));
    ringProgress.setAttribute("stroke-dashoffset", offset.toFixed(2));
  }
  if (gaugePercent) gaugePercent.textContent = `${Math.round(clamped * 100)}%`;
  if (gaugeWrap) gaugeWrap.hidden = false;
  if (standbyEmblem) standbyEmblem.hidden = true;
}

function hideGauge() {
  if (gaugeWrap) gaugeWrap.hidden = true;
  if (standbyEmblem) standbyEmblem.hidden = false;
}

function renderPageHost(rawUrl) {
  if (!pageHost) return;
  if (!rawUrl) {
    pageHost.hidden = true;
    return;
  }
  try {
    const parsed = new URL(rawUrl);
    pageHost.textContent = parsed.host;
    pageHost.hidden = false;
  } catch {
    pageHost.hidden = true;
  }
}

function renderUnavailable(message, canRescan = false) {
  if (stateKicker) stateKicker.textContent = "Standby";
  if (enginePillLabel) enginePillLabel.textContent = "Standby";
  heading.textContent = "Scan unavailable";
  detail.textContent = String(message).slice(0, 240);
  hideGauge();
  fallbackNotice.hidden = true;
  rationaleSection.hidden = true;
  scoreDetails.hidden = true;
  rescan.hidden = !canRescan;
  document.body.dataset.state = "unavailable";
}

function isScannableTab(tab) {
  if (!Number.isInteger(tab?.id) || typeof tab.url !== "string") return false;
  try {
    const protocol = new URL(tab.url).protocol;
    return protocol === "http:" || protocol === "https:";
  } catch {
    return false;
  }
}

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}
