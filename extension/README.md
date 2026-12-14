# phishMe Chrome Extension

The **phishMe** Chrome Manifest V3 extension evaluates ordinary `http://*/*` and `https://*/*` pages locally — giving instant on-device scoring with the bundled V3 **Linear Baseline** (`web/scorer.js`), and unlocking **Fine-Tuned SLM + RAG** grounded explanations when paired with your local `127.0.0.1` V4 service.

## Features

- **State-Driven Visual Clarity**: Color-coded popup hero, toolbar badge, and live radial risk gauge across four states — **Clear** (Emerald-Teal, `OK`), **Suspicious** (Marigold-Amber, `?`), **Possible phishing** (Crimson-Coral, `!`), and **Standby** (Ocean-Cobalt).
- **Grounded Rationale & Citations**: Displays the V4 model's concise explanation alongside color-coded verified `brand:*` and `prec:*` Evidence Citations.
- **Interactive Mode Switcher**: Switch live between `Fine-Tuned RAG (V4)`, `Closed-Book Fine-Tuned`, `Base + RAG (Ablation)`, and `Linear Baseline (V3)`.
- **Active-Tab GPU Protection**: Debounced 350 ms auto-scan on the active tab only, canonical-URL session caching, and a popup toggle for manual-only V4 scanning.
- **Automatic Offline Fallback**: If `v4-serve` is not running or no bearer token is saved, phishMe falls back automatically to the bundled Linear Baseline with a clear notice.

## Build the Extension

From the repository root:

```bash
npm ci
npm test
npm run build:extension -- \
  --model artifacts/v4/models/model-linear.json \
  --outdir extension/dist
```

The build validates `model-linear.json` against the strict `phishme-model-v1` schema, requires an `include_dom` linear artifact, writes an auditable `build-info.json` with SHA-256 hashes, verifies that bundled scripts contain no `eval`, `new Function`, or non-loopback remote URLs, and outputs a self-contained unpacked extension in `extension/dist`.

`extension/dist` contains a local model artifact and is git-ignored. Do not commit it.

## Install in Google Chrome

1. Open `chrome://extensions`.
2. Enable **Developer mode**.
3. Click **Load unpacked** and select `extension/dist`.
4. Pin **phishMe** from Chrome's extensions menu and copy its 32-character Extension ID if you plan to link the local V4 service.
5. Visit any HTTP(S) page and click the toolbar icon to view the live risk gauge, detector mode, and rationale.

A positive classification shows a red `!` badge and a dismissible Shadow DOM warning banner. A negative classification shows an emerald `OK` badge and the wording **No phishing signal detected** — it never claims that a page is safe.

## Linking the Local V4 Service (127.0.0.1)

Start the local FastAPI server allowing only your installed Chrome extension origin:

```bash
python -m phishme v4-serve \
  --store-dir artifacts/v4/store \
  --artifacts-dir artifacts/v4/models \
  --calibration-file artifacts/v4/eval/v4-calibration.json \
  --host 127.0.0.1 \
  --port 8765 \
  --allowed-origin chrome-extension://<YOUR_32_CHAR_EXTENSION_ID>
```

Then open the phishMe popup, expand **Local V4 service (127.0.0.1)**, paste the bearer token (from `PHISHME_V4_TOKEN` or `artifacts/v4/store/.v4-token`), and click **Save local settings**.

## Permissions and Privacy

The extension requests only:

- `storage`: saves per-tab results and canonical-URL cache entries in `chrome.storage.session`, and local detector preferences/token in `chrome.storage.local` (accessible exclusively to extension views, never content scripts).
- `http://*/*` and `https://*/*`: required for top-frame feature and Distilled DOM Card extraction on ordinary webpages.

It does not request `tabs`, browsing history, `webRequest`, `declarativeNetRequest`, downloads, `notifications`, `nativeMessaging`, or remote code permissions.

- **On-device Linear Baseline**: All model evaluation is local. No browsing data is transmitted. The content script sends only the current URL, document title, and allowlisted numeric DOM features to the service worker.
- **Local V4 Thin Client**: Loopback-only (`http://127.0.0.1`), authenticated by a per-install bearer token and strict `Origin` allowlisting. Transmits only the sanitized **Distilled DOM Card** (never raw HTML, user input values, passwords, or URL query parameter values).

Chrome internal pages (`chrome://`), Chrome Web Store pages, and `file://` URLs cannot be scanned and remain in a neutral Standby state.

## Important Limitations

This is an **experimental research model**, not a security boundary and not a substitute for Chrome Safe Browsing.

- Earlier V3 evaluation showed that models with near-perfect PhishPedia validation scores generalized poorly to unseen PhreshPhish data, with high false positive rates.
- Warnings can be false positives, and **No phishing signal detected** does not prove a page is legitimate.
- The extension never blocks navigation or form submission; keep Chrome Safe Browsing enabled and independently verify addresses before entering credentials or payment details.
- While V3 selected the hybrid variant as its in-domain research model, this extension deliberately packages the trained **linear** variant as its built-in on-device **Linear Baseline** (`phishme-model-v1`), alongside optional V4 Fine-Tuned SLM + RAG scoring over `127.0.0.1`. It must not be described as deploying the V3 hybrid model.

## Development and Verification

```bash
# JavaScript scorer parity, V4 thin-client, and extension unit tests
npm test

# Real installed-Chrome E2E tests (headless Chrome)
npm run test:extension:e2e

# Python test suite and lint checks
python -m pytest -q
ruff check src tests
```
