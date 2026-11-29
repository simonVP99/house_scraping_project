"""Security hardening tests: SSRF URL allowlist, photo URL checks, rate limiting, refresh auth, headers."""

from api.app import create_app
from api.security import (
    SlidingWindowRateLimiter,
    is_safe_public_photo_url,
    validate_immoweb_url,
)


class _DummyLoader:
    neighbourhood_summary = None
    analytics_df = None

    def get_stats(self):
        return {}

    def get_today_deals(self):
        return []


class _DummyPred:
    bundle = None

    def predict_from_url(self, url):
        norm, err = validate_immoweb_url(url)
        if err:
            return {"error": err}, 400
        return {"ok": True, "url": norm}, 200

    def predict_from_form_data(self, form_data):
        return {"ok": True}, 200

    def predict_manual(self, form_data):
        return {"ok": True}, 200


class _DummyListings:
    date_used = "2026-11-26"

    def refresh(self):
        return {"count": 10}


def test_immoweb_url_ssrf_blocked():
    # Legit URLs & bare IDs
    u, err = validate_immoweb_url("https://www.immoweb.be/nl/zoekertje/huis/te-koop/gent/9000/21954447")
    assert err is None and u.startswith("https://www.immoweb.be/")

    u2, err2 = validate_immoweb_url("21954447")
    assert err2 is None and u2 == "https://www.immoweb.be/nl/zoekertje/property/te-koop/gent/9000/21954447"

    # SSRF attempts that used to bypass `"immoweb.be" in url`
    bad_urls = [
        "http://127.0.0.1:3000/?immoweb.be",
        "http://169.254.169.254/latest/meta-data/#immoweb.be",
        "https://immoweb.be.evil.com/nl/zoekertje/123",
        "https://evil.com/immoweb.be",
        "https://www.immoweb.be@127.0.0.1:5001/api/health",
        "https://www.immoweb.be:8443/nl/zoekertje/123",
        "http://www.immoweb.be/nl/zoekertje/123",  # non-HTTPS
        "file:///etc/passwd?immoweb.be",
        "https://100.76.158.42:5001/?immoweb.be",
        "https://www.immoweb.be/",
        "123",  # too short to be listing ID
    ]
    for bad in bad_urls:
        u_bad, err_bad = validate_immoweb_url(bad)
        assert u_bad is None and err_bad is not None, f"Should have rejected: {bad}"


def test_photo_url_ssrf_blocked():
    assert is_safe_public_photo_url("https://static.immoweb.be/photos/1/2/3/abc.jpg")
    assert not is_safe_public_photo_url("http://static.immoweb.be/photos/a.jpg")
    assert not is_safe_public_photo_url("https://127.0.0.1/photo.jpg")
    assert not is_safe_public_photo_url("https://100.76.158.42/photo.jpg")
    assert not is_safe_public_photo_url("https://169.254.169.254/latest/meta-data")
    assert not is_safe_public_photo_url("https://learnharness.tail1169fe.ts.net/x.jpg")
    assert not is_safe_public_photo_url("https://localhost/x.jpg")


def test_rate_limiter_enforces_window():
    rl = SlidingWindowRateLimiter()
    for _ in range(3):
        allowed, _ = rl.allow("predict_url", "203.0.113.10", limit=3, window_sec=60.0)
        assert allowed
    allowed, retry = rl.allow("predict_url", "203.0.113.10", limit=3, window_sec=60.0)
    assert not allowed and retry >= 1
    # Different IP still allowed
    allowed_other, _ = rl.allow("predict_url", "203.0.113.11", limit=3, window_sec=60.0)
    assert allowed_other


def test_refresh_blocked_from_cloudflare_and_allowed_from_localhost(monkeypatch):
    app = create_app(loader=_DummyLoader(), pred_service=_DummyPred(), listings_service=_DummyListings())
    app.config["TESTING"] = False
    client = app.test_client()

    # Simulated Cloudflare-proxied public caller -> 403
    r_pub = client.post("/api/listings/refresh", headers={"CF-Connecting-IP": "198.51.100.5"})
    assert r_pub.status_code == 403

    # Direct localhost call (daily_refresh.sh / deploy_vps.sh) -> 200
    r_loc = client.post("/api/listings/refresh", environ_base={"REMOTE_ADDR": "127.0.0.1"})
    assert r_loc.status_code == 200

    # Cloudflare caller WITH valid bearer token -> 200
    monkeypatch.setenv("GHENT_ADMIN_TOKEN", "s3cr3t-token")
    r_tok = client.post(
        "/api/listings/refresh",
        headers={"CF-Connecting-IP": "198.51.100.5", "Authorization": "Bearer s3cr3t-token"},
    )
    assert r_tok.status_code == 200


def test_security_headers_and_endpoint_rate_limit():
    app = create_app(loader=_DummyLoader(), pred_service=_DummyPred(), listings_service=_DummyListings())
    app.config["TESTING"] = False
    client = app.test_client()

    resp = client.get("/api/health")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"

    # Trigger 10/min limit on /api/predict/url for a single CF IP
    hdrs = {"CF-Connecting-IP": "198.51.100.42"}
    for i in range(10):
        r = client.get("/api/predict/url?url=21954447", headers=hdrs)
        assert r.status_code == 200, f"Call {i+1} unexpectedly failed: {r.status_code}"
    r_over = client.get("/api/predict/url?url=21954447", headers=hdrs)
    assert r_over.status_code == 429
    assert "Retry-After" in r_over.headers
