"""Tiny client for the running CrashCase API, shared by simulate_drift.py and verify_live.py."""

from __future__ import annotations

import io
import time

import httpx
from PIL import Image

FINISHED = {"done", "rejected", "failed", "approved", "declined"}


def client(url: str, timeout: float = 60) -> httpx.Client:
    # ngrok's free tier shows a browser warning page unless this header is sent
    headers = {"ngrok-skip-browser-warning": "1"}
    return httpx.Client(base_url=url.rstrip("/"), timeout=timeout, headers=headers)


def jpeg(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def submit(http: httpx.Client, photos: list[tuple[str, bytes]], car: str = "sedan") -> str:
    files = [("files", (name, data, "image/jpeg")) for name, data in photos]
    r = http.post("/claims", files=files, data={"car_category": car})
    r.raise_for_status()
    return r.json()["claim_id"]


def wait(http: httpx.Client, claim_ids: list[str], timeout: float = 900) -> dict[str, dict]:
    """Poll until every claim has finished. Returns claim_id -> claim JSON."""
    done: dict[str, dict] = {}
    deadline = time.monotonic() + timeout
    while len(done) < len(claim_ids):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{len(claim_ids) - len(done)} claims still processing after {timeout}s")
        for cid in claim_ids:
            if cid not in done:
                c = http.get(f"/claims/{cid}").json()
                if c["status"] in FINISHED:
                    done[cid] = c
        if len(done) < len(claim_ids):
            time.sleep(2)
    return done
