import { createScanHandler } from "./background-core.js";
import { validateDomCard } from "./dom-card.js";
import {
  GET_V4_SETTINGS,
  RESCAN_PAGE,
  SCAN_PAGE,
  SCAN_PAGE_V4,
  SET_V4_SETTINGS,
  tabStateKey,
  validateSender,
} from "./protocol.js";
import { badgeForResult } from "./result.js";
import {
  createV4Client,
  createV4ScanCoordinator,
  DEFAULT_V4_ENDPOINT,
  DETECTOR_MODES,
  isLoopbackEndpoint,
} from "./v4-client.js";
import { scoreRecord } from "../../web/scorer.js";

const V4_SETTINGS_KEY = "v4:settings";
const DEFAULT_SETTINGS = Object.freeze({
  mode: "rag_ft",
  autoScanV4: true,
  endpoint: DEFAULT_V4_ENDPOINT,
  token: "",
});

const MODEL_URL = chrome.runtime.getURL("model.json");
const BUILD_INFO_URL = chrome.runtime.getURL("build-info.json");
let resourcesPromise;

const handleScan = createScanHandler({
  extensionId: chrome.runtime.id,
  now: () => new Date().toISOString(),
  loadModel: async () => (await loadResources()).model,
  modelSha256: async () => (await loadResources()).sha256,
  score: scoreRecord,
  store: async (key, result) => chrome.storage.session.set({ [key]: result }),
  setAction: async (tabId, badge) => {
    await Promise.all([
      chrome.action.setBadgeText({ tabId, text: badge.text }),
      chrome.action.setBadgeBackgroundColor({ tabId, color: badge.color }),
      chrome.action.setTitle({ tabId, title: badge.title }),
    ]);
  },
  isCurrent: async (tabId, url) => {
    try {
      return (await chrome.tabs.get(tabId)).url === url;
    } catch {
      return false;
    }
  },
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type === GET_V4_SETTINGS) {
    if (!isExtensionViewSender(sender)) {
      sendResponse({ error: "settings access denied" });
      return false;
    }
    loadV4Settings().then(
      (s) => sendResponse({ mode: s.mode, autoScanV4: s.autoScanV4, endpoint: s.endpoint, hasToken: Boolean(s.token) }),
      () => sendResponse({ mode: DEFAULT_SETTINGS.mode, autoScanV4: DEFAULT_SETTINGS.autoScanV4, endpoint: DEFAULT_SETTINGS.endpoint, hasToken: false }),
    );
    return true;
  }
  if (message?.type === SET_V4_SETTINGS) {
    if (!isExtensionViewSender(sender)) {
      sendResponse({ error: "settings access denied" });
      return false;
    }
    saveV4Settings(message.settings).then(
      (s) => sendResponse({ mode: s.mode, autoScanV4: s.autoScanV4, endpoint: s.endpoint, hasToken: Boolean(s.token) }),
      (err) => sendResponse({ error: String(err?.message || "Invalid settings") }),
    );
    return true;
  }
  if (message?.type === SCAN_PAGE_V4) {
    handleV4Scan(message, sender).then(sendResponse, () => sendResponse(null));
    return true;
  }
  if (message?.type !== SCAN_PAGE) return false;
  handleScan(message, sender).then(
    (result) => sendResponse(result),
    () => sendResponse({
      schema: "phishme-extension-result-v1",
      status: "unavailable",
      label: null,
      probability: null,
      threshold: null,
      url: typeof message?.record?.url === "string" ? message.record.url : "",
      scannedAt: new Date().toISOString(),
      featureVersion: null,
      model: null,
      error: "Scan request rejected",
    }),
  );
  return true;
});

chrome.tabs?.onActivated?.addListener(({ tabId }) => {
  loadV4Settings()
    .then((settings) => {
      if (!settings.autoScanV4 || settings.mode === "linear_baseline" || !settings.token) return;
      chrome.tabs.sendMessage(tabId, { type: RESCAN_PAGE, trigger: "auto" }).catch(() => {});
    })
    .catch(() => {});
});

function isExtensionViewSender(sender) {
  return Boolean(
    sender &&
      sender.id === chrome.runtime.id &&
      !sender.tab &&
      typeof sender.url === "string" &&
      sender.url.startsWith(`chrome-extension://${chrome.runtime.id}/`),
  );
}

async function loadV4Settings() {
  const stored = await chrome.storage.local.get(V4_SETTINGS_KEY);
  const raw = stored[V4_SETTINGS_KEY];
  if (!raw || typeof raw !== "object") return { ...DEFAULT_SETTINGS };
  return {
    mode: DETECTOR_MODES.includes(raw.mode) ? raw.mode : DEFAULT_SETTINGS.mode,
    autoScanV4: typeof raw.autoScanV4 === "boolean" ? raw.autoScanV4 : DEFAULT_SETTINGS.autoScanV4,
    endpoint: isLoopbackEndpoint(raw.endpoint) ? raw.endpoint : DEFAULT_SETTINGS.endpoint,
    token: typeof raw.token === "string" ? raw.token.trim().slice(0, 256) : "",
  };
}

async function saveV4Settings(patch) {
  const current = await loadV4Settings();
  const next = {
    mode: DETECTOR_MODES.includes(patch?.mode) ? patch.mode : current.mode,
    autoScanV4: typeof patch?.autoScanV4 === "boolean" ? patch.autoScanV4 : current.autoScanV4,
    endpoint: patch?.endpoint ? String(patch.endpoint).trim() : current.endpoint,
    token:
      typeof patch?.token === "string" && patch.token.trim()
        ? patch.token.trim().slice(0, 256)
        : current.token,
  };
  if (!isLoopbackEndpoint(next.endpoint)) {
    throw new Error("Endpoint must be a loopback http://127.0.0.1 URL");
  }
  await chrome.storage.local.set({ [V4_SETTINGS_KEY]: next });
  return next;
}

async function handleV4Scan(message, sender) {
  const settings = await loadV4Settings();
  if (settings.mode === "linear_baseline") {
    return null;
  }
  const tabId = validateSender(sender, message?.record?.url, chrome.runtime.id);
  const card = validateDomCard(message?.domCard);
  const client = createV4Client({ endpoint: settings.endpoint, token: settings.token });
  const coordinator = createV4ScanCoordinator({
    v4Client: client,
    linearScan: async () => handleScan({ type: SCAN_PAGE, record: message.record }, sender),
    getSettings: async () => settings,
    getCached: async (key) => (await chrome.storage.session.get(key))[key],
    setCached: async (key, value) => chrome.storage.session.set({ [key]: value }),
    isActiveTab: async (id) => {
      try {
        const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
        return active?.id === id;
      } catch {
        return false;
      }
    },
  });

  const result = await coordinator.scan({
    tabId,
    url: message.record.url,
    card,
    trigger: message?.trigger === "manual" ? "manual" : "auto",
  });
  await chrome.storage.session.set({ [tabStateKey(tabId)]: result });
  const badge = badgeForResult(result);
  await Promise.all([
    chrome.action.setBadgeText({ tabId, text: badge.text }),
    chrome.action.setBadgeBackgroundColor({ tabId, color: badge.color }),
    chrome.action.setTitle({ tabId, title: badge.title }),
  ]);
  return result;
}

chrome.tabs?.onUpdated?.addListener((tabId, changeInfo) => {
  if (changeInfo.status !== "loading") return;
  Promise.all([
    chrome.storage.session.remove(`tab:${tabId}`),
    chrome.action.setBadgeText({ tabId, text: "" }),
    chrome.action.setTitle({ tabId, title: "phishMe: scan unavailable" }),
  ]).catch(() => {});
});

chrome.tabs?.onRemoved?.addListener((tabId) => {
  chrome.storage.session.remove(`tab:${tabId}`).catch(() => {});
});

function loadResources() {
  if (!resourcesPromise) {
    resourcesPromise = Promise.all([fetchPackaged(MODEL_URL), fetchPackaged(BUILD_INFO_URL)])
      .then(async ([modelBytes, buildInfoBytes]) => {
        const modelText = new TextDecoder("utf-8", { fatal: true }).decode(modelBytes);
        const buildInfoText = new TextDecoder("utf-8", { fatal: true }).decode(buildInfoBytes);
        const buildInfo = JSON.parse(buildInfoText);
        if (buildInfo?.schema !== "phishme-extension-build-v1") throw new Error("invalid build metadata");
        if (!/^[0-9a-f]{64}$/.test(buildInfo.model_sha256)) throw new Error("invalid model hash metadata");
        const sha256 = await sha256Hex(modelBytes);
        if (sha256 !== buildInfo.model_sha256) throw new Error("packaged model hash mismatch");
        const model = JSON.parse(modelText);
        scoreRecord(model, { url: "", title: "", dom: {} });
        return Object.freeze({ model, sha256 });
      })
      .catch((error) => {
        resourcesPromise = undefined;
        throw error;
      });
  }
  return resourcesPromise;
}

async function fetchPackaged(url) {
  const parsed = new URL(url);
  if (parsed.protocol !== "chrome-extension:" || parsed.host !== chrome.runtime.id) {
    throw new Error("refusing non-packaged resource");
  }
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error("packaged resource unavailable");
  return new Uint8Array(await response.arrayBuffer());
}

async function sha256Hex(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
}
