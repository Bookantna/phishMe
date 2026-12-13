from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("faiss")
fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient

from phishme.dom_card import extract_dom_card
from phishme.rag import EvidenceStore, HashingEmbedder
from phishme.service import DetectorRegistry, create_app, validate_loopback_host
from phishme.v4_eval import MockSlmBackend, prepare_v4_splits


def _build_registry(tmp_path: Path) -> tuple[DetectorRegistry, EvidenceStore]:
    rows = []
    for i in range(20):
        phish = i % 2 == 1
        url = f"https://paypa1-alert-{i}.com/login" if phish else f"https://docs-ref-{i}.org/page"
        html = (
            "<html><head><title>PayPal Verify</title></head><body><input type='password'></body></html>"
            if phish
            else "<html><head><title>Docs</title></head><body><p>Reference</p></body></html>"
        )
        rows.append({"url": url, "html": html, "label": 1 if phish else 0, "split": "train"})
    splits = prepare_v4_splits(rows, seed=42)
    store = EvidenceStore.build(splits["train"], embedder=HashingEmbedder(dimension=64), output_dir=tmp_path / "store")
    registry = DetectorRegistry(store=store, slm_backend=MockSlmBackend())
    return registry, store


def test_validate_loopback_host_rejects_non_loopback_addresses():
    assert validate_loopback_host("127.0.0.1") == "127.0.0.1"
    for bad in ("0.0.0.0", "localhost", "::1", "192.168.1.10", "example.com", ""):
        with pytest.raises(ValueError, match="127.0.0.1"):
            validate_loopback_host(bad)


def test_service_enforces_bearer_token_origin_allowlist_and_strict_dom_card_schema(tmp_path: Path):
    registry, store = _build_registry(tmp_path)
    token = "test-secret-token-1234567890"
    allowed_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    app = create_app(registry, bearer_token=token, allowed_origins=(allowed_origin,))

    try:
        client = TestClient(app)

        # Health endpoint allows CLI (no Origin) and configured extension origin, rejects arbitrary web origin
        assert client.get("/health").status_code == 200
        assert client.get("/health", headers={"Origin": allowed_origin}).status_code == 200
        assert client.get("/health", headers={"Origin": "https://evil-site.com"}).status_code == 403

        card = extract_dom_card(
            "https://secure-paypa1-check.com/signin",
            "<html><head><title>PayPal Security</title></head>"
            "<body><h1>Confirm PayPal Password</h1>"
            "<form action='https://evil-drop.net/p'><input type='password'></form></body></html>",
        )
        body = {"mode": "rag_ft", "dom_card": card.to_dict()}

        # Missing or wrong bearer token -> 401
        assert client.post("/v1/analyze", json=body).status_code == 401
        assert (
            client.post("/v1/analyze", json=body, headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )

        # Evil Origin even with valid token -> 403
        assert (
            client.post(
                "/v1/analyze",
                json=body,
                headers={"Authorization": f"Bearer {token}", "Origin": "https://attacker.com"},
            ).status_code
            == 403
        )

        # Valid token + allowed extension Origin -> 200 with grounded verdict and citations
        resp = client.post(
            "/v1/analyze",
            json=body,
            headers={"Authorization": f"Bearer {token}", "Origin": allowed_origin},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["verdict"]["schema"] == "phishme-verdict-v4"
        assert data["verdict"]["detector_mode"] == "rag_ft"
        assert data["verdict"]["citation_faithful"] is True
        assert data["evidence"]["brand_matches"]
        assert resp.headers.get("access-control-allow-origin") == allowed_origin

        # Closed-book mode returns empty evidence and works on same service
        cb_resp = client.post(
            "/v1/analyze",
            json={"mode": "closed_book_ft", "dom_card": card.to_dict()},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert cb_resp.status_code == 200
        assert cb_resp.json()["verdict"]["detector_mode"] == "closed_book_ft"
        assert cb_resp.json()["evidence"] is None

        # Rejects raw HTML field inside dom_card
        bad_card = dict(card.to_dict(), html="<html>forbidden</html>")
        bad_resp = client.post(
            "/v1/analyze",
            json={"mode": "rag_ft", "dom_card": bad_card},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bad_resp.status_code == 400

        # When allowed_origins is omitted, ANY browser Origin header is rejected with 403
        strict_client = TestClient(create_app(registry, bearer_token=token))
        assert strict_client.get("/health").status_code == 200
        assert strict_client.get("/health", headers={"Origin": allowed_origin}).status_code == 403
    finally:
        store.close()
