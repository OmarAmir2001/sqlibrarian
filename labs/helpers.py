# labs/helpers.py
"""What every lab shares: the API address, logging in, and printing a check."""

import httpx

from sqlibrarian.core.config import get_settings

API = get_settings().API_URL


def client() -> httpx.Client:
    return httpx.Client(base_url=API, timeout=120)


def login(http: httpx.Client, username: str) -> dict:
    """Log in as one fake user (they all share DEMO_PASSWORD) and return the auth header."""
    password = get_settings().require("DEMO_PASSWORD")
    r = http.post("/auth/login", json={"username": username, "password": password})
    if r.status_code != 200:
        raise SystemExit(
            f"Could not log in as {username}: {r.text}\nRun: uv run python db/seed_users.py"
        )
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def check(name: str, ok: bool) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return ok


def reachable(http: httpx.Client) -> None:
    """Stop with a clear message when the API is not running."""
    try:
        http.get("/health")
    except httpx.HTTPError:
        raise SystemExit(
            f"The API is not answering at {API}. Start it:\n"
            "  uv run uvicorn sqlibrarian.api.main:app --port 8000\n"
            "or: docker compose --env-file .env -f infra/docker-compose.yml up -d --build"
        ) from None


def summary(results: list[bool]) -> None:
    print(f"\n{sum(results)} of {len(results)} checks passed")
    if not all(results):
        raise SystemExit(1)
