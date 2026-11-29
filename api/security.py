"""Security helpers for Ghent AVM API:
- Strict Immoweb URL validation (closes SSRF on /api/predict/url)
- Per-IP sliding-window rate limiter (protects home IP, GPU RAM, and VPS container)
- Heavy inference concurrency semaphore (prevents concurrent MPS/CPU OOM spikes)
- Admin/localhost authorization for mutating endpoints (/api/listings/refresh)
- Standard HTTP security response headers
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import threading
import time
from collections import deque
from urllib.parse import urlparse

from flask import Request, Response

ALLOWED_IMMOWEB_HOSTS = frozenset({"www.immoweb.be", "immoweb.be"})
ALLOWED_PHOTO_HOST_SUFFIXES = (".immoweb.be", ".immoweb.be.", ".cloudfront.net")


def validate_immoweb_url(raw_input: str | None) -> tuple[str | None, str | None]:
    """Normalize and strictly validate an Immoweb URL or bare numeric listing ID.

    Returns `(normalized_url, error_message)`. Only `https://` URLs whose exact
    hostname is `www.immoweb.be` or `immoweb.be` (no userinfo, no custom port)
    are accepted, eliminating SSRF against localhost/Tailscale/LAN/cloud metadata.
    """
    raw = (raw_input or "").strip()
    if not raw:
        return None, "Please enter a valid Immoweb URL or listing ID"

    if raw.isdigit() and 6 <= len(raw) <= 12:
        return f"https://www.immoweb.be/nl/zoekertje/property/te-koop/gent/9000/{raw}", None

    if len(raw) > 512:
        return None, "URL is too long"

    # Disallow whitespace or control chars
    if any(ord(ch) < 33 for ch in raw):
        return None, "Invalid characters in URL"

    try:
        parsed = urlparse(raw)
    except ValueError:
        return None, "Please enter a valid Immoweb URL or listing ID"

    if parsed.scheme.lower() != "https":
        return None, "Only https://www.immoweb.be/ URLs (or a numeric listing ID) are allowed"

    if parsed.username or parsed.password:
        return None, "Invalid Immoweb URL"

    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in ALLOWED_IMMOWEB_HOSTS:
        return None, "Only https://www.immoweb.be/ URLs (or a numeric listing ID) are allowed"

    if parsed.port not in (None, 443):
        return None, "Invalid port in Immoweb URL"

    if not parsed.path or parsed.path == "/":
        return None, "Please enter a full Immoweb listing URL or listing ID"

    return raw, None


def is_safe_public_photo_url(url: str) -> bool:
    """Validate that a listing photo URL is HTTPS on a public non-private host."""
    try:
        p = urlparse((url or "").strip())
    except ValueError:
        return False
    if p.scheme.lower() != "https" or not p.hostname or p.username or p.password:
        return False
    if p.port not in (None, 443):
        return False
    host = p.hostname.lower().rstrip(".")
    # Reject raw IPs (covers 127.0.0.1, 10.x, 100.x Tailscale, 169.254.169.254, ::1)
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        pass
    if host == "localhost" or host.endswith(".local") or host.endswith(".internal") or host.endswith(".ts.net"):
        return False
    return True


def get_client_ip(req: Request) -> str:
    """Extract client IP, honoring Cloudflare's CF-Connecting-IP when behind cloudflared."""
    cf_ip = req.headers.get("CF-Connecting-IP")
    if cf_ip:
        return cf_ip.strip()
    xff = req.headers.get("X-Forwarded-For")
    if xff:
        return xff.split(",")[0].strip()
    return req.remote_addr or "unknown"


def is_local_or_authorized(req: Request) -> bool:
    """Allow localhost/Tailscale-direct calls or valid Bearer token for admin endpoints."""
    # Never trust a proxied Cloudflare request as "local"
    if req.headers.get("CF-Connecting-IP") or req.headers.get("CF-Ray"):
        token = os.environ.get("GHENT_ADMIN_TOKEN", "").strip()
        if not token:
            return False
        auth = req.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return hmac.compare_digest(auth[7:].strip(), token)
        return False

    remote = (req.remote_addr or "").strip()
    if remote in ("127.0.0.1", "::1", "localhost"):
        return True

    token = os.environ.get("GHENT_ADMIN_TOKEN", "").strip()
    if token:
        auth = req.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), token):
            return True
    return False


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}
        self._last_gc = time.monotonic()

    def allow(self, bucket: str, client_ip: str, limit: int, window_sec: float = 60.0) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)`."""
        if os.environ.get("GHENT_DISABLE_RATE_LIMIT", "").lower() in ("1", "true", "yes"):
            return True, 0
        now = time.monotonic()
        cutoff = now - window_sec
        key = (bucket, client_ip)
        with self._lock:
            # Periodic cleanup so memory stays bounded even under IP churn
            if now - self._last_gc > 300.0:
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] < now - 300.0]
                for k in stale:
                    del self._buckets[k]
                self._last_gc = now

            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_sec - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0


# Shared concurrency gate for heavy PyTorch (SigLIP2 + SO400M + E5) inference.
# Serializes live multimodal jobs on the Mac so burst traffic cannot OOM MPS/RAM.
HEAVY_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(
    max(1, int(os.environ.get("GHENT_MAX_CONCURRENT_HEAVY", "1")))
)


def apply_security_headers(response: Response, path: str | None = None) -> Response:
    """Attach baseline security headers without breaking Leaflet tiles or Immoweb photo thumbnails.

    The embeddable `/widget` route (Issue #33 Phase 2) intentionally omits `X-Frame-Options: DENY`
    and sets a permissive `frame-ancestors *` CSP so it can be embedded via `<iframe>` while every
    other route remains strictly clickjacking-protected (`X-Frame-Options: DENY` + `frame-ancestors 'none'`).
    """
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    p = (path or "").strip()
    if p == "/widget" or p.startswith("/widget/"):
        response.headers.pop("X-Frame-Options", None)
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors *")
    else:
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    return response
