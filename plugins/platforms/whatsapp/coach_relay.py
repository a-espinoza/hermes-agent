"""Fail-closed inbound relay for the dedicated COACH WhatsApp group."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit


@dataclass(frozen=True)
class CoachInboundSettings:
    endpoint: str
    group_jid: str
    shared_secret: str
    timeout_seconds: float = 185.0


def _require_owner_only(path: Path) -> None:
    try:
        mode = path.stat().st_mode & 0o777
    except OSError as exc:
        raise RuntimeError(f"COACH configuration file is unavailable: {path}") from exc
    if mode & 0o077:
        raise RuntimeError(f"COACH configuration file must be owner-only: {path}")


def _read_env_value(path: Path, key: str) -> str:
    _require_owner_only(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"COACH secret file is unreadable: {path}") from exc
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if not value:
            break
        return value
    raise RuntimeError(f"{key} is missing from the configured COACH secret file")


def load_coach_inbound_settings(extra: Mapping[str, Any]) -> Optional[CoachInboundSettings]:
    """Load Phase 2 configuration without putting the shared secret in YAML."""
    endpoint = str(extra.get("coach_inbound_url") or "").strip()
    if not endpoint:
        return None

    parsed = urlsplit(endpoint)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise RuntimeError("COACH inbound URL must be a plain HTTPS endpoint")

    group_path_raw = str(extra.get("coach_group_jid_file") or "").strip()
    secret_path_raw = str(extra.get("coach_secret_env_file") or "").strip()
    if not group_path_raw or not secret_path_raw:
        raise RuntimeError("COACH group and secret file paths are required")

    group_path = Path(group_path_raw).expanduser()
    _require_owner_only(group_path)
    try:
        group_jid = group_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"COACH group JID file is unreadable: {group_path}") from exc
    if not group_jid or not group_jid.endswith("@g.us"):
        raise RuntimeError("COACH group JID file does not contain a group JID")

    shared_secret = _read_env_value(
        Path(secret_path_raw).expanduser(),
        "HERMES_SHARED_SECRET",
    )

    timeout_raw = extra.get("coach_inbound_timeout_seconds", 185.0)
    try:
        timeout_seconds = float(timeout_raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("COACH inbound timeout must be numeric") from exc
    if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 300:
        raise RuntimeError("COACH inbound timeout must be between 1 and 300 seconds")

    return CoachInboundSettings(
        endpoint=endpoint,
        group_jid=group_jid,
        shared_secret=shared_secret,
        timeout_seconds=timeout_seconds,
    )


def _timestamp_to_iso(value: Any) -> Optional[str]:
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(timestamp) or timestamp <= 0:
        return None
    if timestamp > 10_000_000_000:
        timestamp /= 1000.0
    try:
        rendered = datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None
    return rendered.replace("+00:00", "Z")


class CoachInboundRelay:
    """Classify COACH-group events and build the authenticated API request."""

    def __init__(self, settings: CoachInboundSettings, *, id_capacity: int = 2048):
        self.settings = settings
        self._id_capacity = max(32, int(id_capacity))
        self._seen_order: deque[str] = deque()
        self._seen_ids: set[str] = set()
        self._sent_order: deque[str] = deque()
        self._sent_ids: set[str] = set()

    def matches_group(self, data: Mapping[str, Any]) -> bool:
        return str(data.get("chatId") or "").strip() == self.settings.group_jid

    def _remember(self, value: str, order: deque[str], values: set[str]) -> bool:
        if value in values:
            return False
        values.add(value)
        order.append(value)
        while len(order) > self._id_capacity:
            values.discard(order.popleft())
        return True

    def remember_sent_message_ids(self, message_ids) -> None:
        for raw_id in message_ids or ():
            message_id = str(raw_id or "").strip()
            if message_id:
                self._remember(message_id, self._sent_order, self._sent_ids)

    def prepare(
        self,
        data: Mapping[str, Any],
        *,
        sender_allowed: Callable[[str], bool],
    ) -> tuple[Optional[dict[str, str]], str]:
        if not self.matches_group(data):
            return None, "not_coach_group"

        message_id = str(data.get("messageId") or "").strip()
        if bool(data.get("fromMe")):
            return None, "from_me"
        if message_id and message_id in self._sent_ids:
            return None, "sent_echo"

        sender_id = str(data.get("senderId") or "").strip()
        if not sender_id or not sender_allowed(sender_id):
            return None, "sender_not_allowed"

        native_type = str(data.get("nativeType") or "").strip()
        media_type = str(data.get("mediaType") or "").strip()
        if (
            bool(data.get("hasMedia"))
            or media_type
            or native_type not in {"conversation", "extendedTextMessage"}
        ):
            return None, "non_text"

        text = data.get("body")
        if not isinstance(text, str) or not text.strip():
            return None, "empty_text"
        if not message_id:
            return None, "missing_message_id"

        received_at = _timestamp_to_iso(data.get("timestamp"))
        if not received_at:
            return None, "invalid_timestamp"

        if not self._remember(message_id, self._seen_order, self._seen_ids):
            return None, "duplicate_message_id"

        return {
            "text": text,
            "channel": "whatsapp",
            "external_id": message_id,
            "received_at": received_at,
        }, "forward"

    @staticmethod
    def reply_text(status: int, payload: Any) -> Optional[str]:
        if status != 200 or not isinstance(payload, dict):
            return None
        if payload.get("duplicate") is True:
            return None
        text = payload.get("text")
        if not isinstance(text, str) or not text:
            return None
        return text
