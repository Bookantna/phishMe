import { GET_V4_SETTINGS, RESCAN_PAGE, SET_V4_SETTINGS, tabStateKey } from "./protocol.js";

const heading = document.querySelector("#status-heading");
const detail = document.querySelector("#status-detail");
const fallbackNotice = document.querySelector("#fallback-notice");
const rationaleSection = document.querySelector("#rationale-section");
const rationaleText = document.querySelector("#rationale-text");
const citationList = document.querySelector("#citation-list");
const scoreDetails = document.querySelector("#score-details");
const detectorValue = document.querySelector("#detector-value");
const scoreValue = document.querySelector("#score-value");
const thresholdRow = document.querySelector("#threshold-row");
const thresholdValue = document.querySelector("#threshold-value");
const modeSelect = document.querySelector("#mode-select");
const autoScanToggle = document.querySelector("#auto-scan-toggle");
const tokenInput = document.querySelector("#v4-token");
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

initialize().catch(() => renderUnavailable("This page cannot be scanned."));
rescan.addEventListener("click", rescanActiveTab);
modeSelect?.addEventListener("change", () => persistSettings({ mode: modeSelect.value }, true));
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
    renderUnavailable("This page cannot be scanned. phishMe runs only on ordinary HTTP(S) pages.");
    return;
  }
  await renderStoredResult();
}

async function loadSettings() {
  try {
    const settings = await chrome.runtime.sendMessage({ type: GET_V4_SETTINGS });
    if (settings && typeof settings === "object") {
      if (modeSelect && settings.mode) modeSelect.value = settings.mode;
      if (autoScanToggle && typeof settings.autoScanV4 === "boolean") {
        autoScanToggle.checked = settings.autoScanV4;
      }
      if (tokenInput) {
        tokenInput.value = "";
        tokenInput.placeholder = settings.hasToken
          ? "Token configured (enter new to replace)"
          : "Paste token from v4-serve";
      }
    }
  } catch {
    // Settings optional; continue with defaults.
  }
}

async function persistSettings(patch, triggerRescan) {
  try {
    const updated = await chrome.runtime.sendMessage({ type: SET_V4_SETTINGS, settings: patch });
    if (updated?.error) {
      rescanStatus.textContent = updated.error;
      return;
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
  rescanStatus.textContent = "Scanning…";
  try {
    const result = await chrome.tabs.sendMessage(activeTab.id, { type: RESCAN_PAGE });
    if (result?.url === activeTab.url) renderResult(result);
    else await renderStoredResult();
    rescanStatus.textContent = "Scan complete.";
  } catch {
    renderUnavailable("The page could not be scanned. Reload it and try again.", true);
    rescanStatus.textContent = "Scan unavailable.";
  } finally {
    rescan.disabled = false;
  }
}

function renderResult(result) {
  scoreDetails.hidden = true;
  rationaleSection.hidden = true;
  fallbackNotice.hidden = true;
  rescan.hidden = false;

  if (result.status === "possible-phishing") {
    heading.textContent = result.displayLabel || "Possible phishing";
    detail.textContent = "The experimental phishMe model detected a phishing signal. Verify the address before entering sensitive information.";
    document.body.dataset.state = "warning";
  } else if (result.status === "suspicious") {
    heading.textContent = result.displayLabel || "Suspicious signal";
    detail.textContent = "The model detected moderate phishing indicators. Independently verify this site before signing in.";
    document.body.dataset.state = "suspicious";
  } else if (result.status === "no-signal") {
    heading.textContent = result.displayLabel || "No phishing signal detected";
    detail.textContent = "The model did not cross its warning threshold. This does not prove the page is legitimate.";
    document.body.dataset.state = "clear";
  } else {
    renderUnavailable(result.error || "The scan is unavailable.", true);
    return;
  }

  if (result.fallbackNotice) {
    fallbackNotice.textContent = result.fallbackNotice;
    fallbackNotice.hidden = false;
  }

  if (result.rationale) {
    rationaleText.textContent = result.rationale;
    citationList.replaceChildren();
    if (Array.isArray(result.evidenceCitations) && result.evidenceCitations.length > 0) {
      for (const cid of result.evidenceCitations) {
        const li = document.createElement("li");
        li.textContent = cid;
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
  scoreValue.textContent = formatPercent(result.probability);
  if (typeof result.threshold === "number") {
    thresholdValue.textContent = formatPercent(result.threshold);
    thresholdRow.hidden = false;
  } else {
    thresholdRow.hidden = true;
  }
  scoreDetails.hidden = false;
}

function renderUnavailable(message, canRescan = false) {
  heading.textContent = "Scan unavailable";
  detail.textContent = String(message).slice(0, 240);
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
