"""Signed-in FPL calls: read your team, make transfers, set the starting 11.

FPL signs in through PingOne (account.premierleague.com). The website keeps a refresh
token in the browser; we start from a copy of it and swap it for a short-lived access
token whenever we need one. PingOne hands back a new refresh token every time and the
old one stops working, so the new one is saved before anything else happens.

Endpoints and client id follow the open-source mgphp/fpl-mcp project.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import requests

from .data.fpl_api import BASE_URL, HEADERS

log = logging.getLogger(__name__)

TOKEN_URL = "https://account.premierleague.com/as/token"
CLIENT_ID = "bfcbaf69-aade-4c1b-8f00-c1cb8a193030"


class TokenStore(Protocol):
    def load(self) -> str: ...
    def save(self, token: str) -> None: ...


class FileTokenStore:
    """Local file, readable only by you. Fine for a laptop; AWS uses SSM instead."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else Path.home() / ".fpl" / "refresh_token"

    def load(self) -> str:
        return self.path.read_text().strip()

    def save(self, token: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(token)
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)


class SSMTokenStore:
    """AWS Systems Manager Parameter Store, encrypted (SecureString)."""

    def __init__(self, name: str = "/fpl-agent/refresh-token", client=None):
        import boto3

        self.name = name
        self.ssm = client or boto3.client("ssm")

    def load(self) -> str:
        return self.ssm.get_parameter(Name=self.name, WithDecryption=True)["Parameter"]["Value"]

    def save(self, token: str) -> None:
        self.ssm.put_parameter(Name=self.name, Value=token, Type="SecureString", Overwrite=True)


def parse_pasted_token(text: str) -> str:
    """Accept either the bare refresh token or the whole oidc.user JSON blob."""
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)["refresh_token"]
    return text


class FPLAccount:
    def __init__(self, entry_id: int, store: TokenStore, session: requests.Session | None = None):
        self.entry_id = int(entry_id)
        self.store = store
        self.session = session or requests.Session()
        self._access: str | None = None
        self._expires = 0.0

    # --- auth -------------------------------------------------------------------------
    def _refresh(self) -> None:
        resp = self.session.post(
            TOKEN_URL,
            data={"grant_type": "refresh_token", "refresh_token": self.store.load(),
                  "client_id": CLIENT_ID},
            headers={"Content-Type": "application/x-www-form-urlencoded",
                     "Accept": "application/json", "User-Agent": HEADERS["User-Agent"]},
            timeout=30,
        )
        payload = resp.json() if resp.content else {}
        if resp.status_code != 200 or "access_token" not in payload:
            raise RuntimeError(f"FPL sign-in refresh failed: {resp.status_code} "
                               f"{payload.get('error', '')} {payload.get('error_description', '')}")
        if payload.get("refresh_token"):
            self.store.save(payload["refresh_token"])  # the old one is now dead
        self._access = payload["access_token"]
        self._expires = time.time() + payload.get("expires_in", 300) - 30

    def _headers(self, page: str) -> dict:
        if not self._access or time.time() > self._expires:
            self._refresh()
        return {**HEADERS, "X-API-Authorization": f"Bearer {self._access}",
                "Content-Type": "application/json",
                "Origin": "https://fantasy.premierleague.com",
                "Referer": f"https://fantasy.premierleague.com/{page}"}

    def _call(self, method: str, path: str, page: str, body: dict | None = None):
        url = f"{BASE_URL}/{path.lstrip('/')}"
        resp = self.session.request(method, url, headers=self._headers(page), json=body, timeout=30)
        if resp.status_code in (401, 403):  # token may have just expired; try once more
            self._access = None
            resp = self.session.request(method, url, headers=self._headers(page), json=body,
                                        timeout=30)
        if not resp.ok:
            raise RuntimeError(f"FPL {method} {path} failed: {resp.status_code} {resp.text[:500]}")
        return resp.json() if resp.content else {"ok": True}

    # --- reads --------------------------------------------------------------------------
    def my_team(self) -> dict:
        """Squad with real selling prices, bank, free transfers and chips."""
        return self._call("GET", f"my-team/{self.entry_id}/", "my-team")

    # --- writes -------------------------------------------------------------------------
    def transfer(self, gw: int, moves: list[dict], confirmed: bool) -> dict:
        """moves: [{element_in, element_out, purchase_price, selling_price}].

        WARNING: despite the flag's name, FPL makes the transfer even with
        confirmed=False. There is no dry run. Only call this when you mean it."""
        if not confirmed:
            raise ValueError("Refusing to send an unconfirmed transfer: FPL treats it as real")
        body = {"chip": None, "entry": self.entry_id, "event": gw, "transfers": moves,
                "confirmed": confirmed}
        return self._call("POST", "transfers/", "transfers", body)

    def set_team(self, picks: list[dict]) -> dict:
        """picks: all 15, positions 1-11 starting, 12 bench keeper, 13-15 bench order."""
        return self._call("POST", f"my-team/{self.entry_id}/", "my-team",
                          {"picks": picks, "chip": None})


def picks_payload(xi: list[int], bench: list[int], captain: int, vice: int,
                  positions: dict[int, str]) -> list[dict]:
    """Starting 11 ordered keeper, defenders, midfielders, forwards, then the bench."""
    order = ("GKP", "DEF", "MID", "FWD")
    xi = sorted(xi, key=lambda p: order.index(positions[p]))
    picks = []
    for slot, pid in enumerate(xi + bench, start=1):
        picks.append({
            "element": int(pid),
            "position": slot,
            "is_captain": pid == captain,
            "is_vice_captain": pid == vice,
            "multiplier": 2 if pid == captain else (1 if slot <= 11 else 0),
        })
    return picks


def log_action(path: Path, kind: str, payload: dict, response: dict | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.now(UTC).isoformat(), "kind": kind, "payload": payload,
             "response": response}
    with path.open("a") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
