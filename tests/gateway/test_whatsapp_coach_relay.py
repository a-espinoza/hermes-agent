import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
from plugins.platforms.whatsapp.coach_relay import (
    CoachInboundRelay,
    load_coach_inbound_settings,
)


@pytest.fixture
def secure_files(tmp_path):
    group_file = tmp_path / "group-jid"
    group_file.write_text("120000000000000000@g.us\n", encoding="utf-8")
    group_file.chmod(0o600)
    secret_file = tmp_path / ".env"
    secret_file.write_text('HERMES_SHARED_SECRET="shared-secret"\n', encoding="utf-8")
    secret_file.chmod(0o600)
    return group_file, secret_file


def test_load_settings_from_owner_only_files(secure_files):
    group_file, secret_file = secure_files

    settings = load_coach_inbound_settings(
        {
            "coach_inbound_url": "https://coach.example/api/chat/inbound",
            "coach_group_jid_file": str(group_file),
            "coach_secret_env_file": str(secret_file),
            "coach_inbound_timeout_seconds": 185,
        }
    )

    assert settings is not None
    assert settings.endpoint == "https://coach.example/api/chat/inbound"
    assert settings.group_jid == "120000000000000000@g.us"
    assert settings.shared_secret == "shared-secret"
    assert settings.timeout_seconds == 185


@pytest.mark.parametrize(
    "url",
    [
        "http://coach.example/api/chat/inbound",
        "https://user:pass@coach.example/api/chat/inbound",
        "https://coach.example/api/chat/inbound?redirect=1",
        "https://coach.example/api/chat/inbound#fragment",
    ],
)
def test_load_settings_rejects_unsafe_endpoint(secure_files, url):
    group_file, secret_file = secure_files
    with pytest.raises(RuntimeError, match="HTTPS endpoint"):
        load_coach_inbound_settings(
            {
                "coach_inbound_url": url,
                "coach_group_jid_file": str(group_file),
                "coach_secret_env_file": str(secret_file),
            }
        )


def test_load_settings_rejects_world_readable_secret(secure_files):
    group_file, secret_file = secure_files
    secret_file.chmod(0o644)
    with pytest.raises(RuntimeError, match="owner-only"):
        load_coach_inbound_settings(
            {
                "coach_inbound_url": "https://coach.example/api/chat/inbound",
                "coach_group_jid_file": str(group_file),
                "coach_secret_env_file": str(secret_file),
            }
        )


def _relay(secure_files):
    group_file, secret_file = secure_files
    settings = load_coach_inbound_settings(
        {
            "coach_inbound_url": "https://coach.example/api/chat/inbound",
            "coach_group_jid_file": str(group_file),
            "coach_secret_env_file": str(secret_file),
        }
    )
    return CoachInboundRelay(settings)


def _message(**overrides):
    message = {
        "messageId": "wamid-001",
        "chatId": "120000000000000000@g.us",
        "senderId": "andres@lid",
        "isGroup": True,
        "fromMe": False,
        "body": "what's my plan today?",
        "hasMedia": False,
        "mediaType": "",
        "nativeType": "conversation",
        "timestamp": 1_753_420_800,
    }
    message.update(overrides)
    return message


def test_prepare_forwards_only_exact_group_and_allowed_author(secure_files):
    relay = _relay(secure_files)

    prepared, reason = relay.prepare(
        _message(),
        sender_allowed=lambda sender: sender == "andres@lid",
    )

    assert reason == "forward"
    assert prepared == {
        "text": "what's my plan today?",
        "channel": "whatsapp",
        "external_id": "wamid-001",
        "received_at": "2025-07-25T05:20:00Z",
    }
    assert relay.matches_group(_message()) is True
    assert relay.matches_group(_message(chatId="other@g.us")) is False


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"senderId": "stranger@lid"}, "sender_not_allowed"),
        ({"fromMe": True}, "from_me"),
        ({"messageId": "sent-001"}, "sent_echo"),
        ({"hasMedia": True, "mediaType": "image", "nativeType": "imageMessage"}, "non_text"),
        ({"mediaType": "poll", "nativeType": "pollCreationMessage"}, "non_text"),
        ({"body": "   "}, "empty_text"),
        ({"messageId": ""}, "missing_message_id"),
        ({"timestamp": None}, "invalid_timestamp"),
    ],
)
def test_prepare_consumes_but_does_not_forward_disallowed_events(
    secure_files, overrides, reason
):
    relay = _relay(secure_files)
    relay.remember_sent_message_ids(["sent-001"])

    prepared, actual_reason = relay.prepare(
        _message(**overrides),
        sender_allowed=lambda sender: sender == "andres@lid",
    )

    assert prepared is None
    assert actual_reason == reason


def test_prepare_suppresses_redelivery_by_message_id(secure_files):
    relay = _relay(secure_files)

    first, first_reason = relay.prepare(_message(), sender_allowed=lambda _: True)
    second, second_reason = relay.prepare(_message(), sender_allowed=lambda _: True)

    assert first is not None
    assert first_reason == "forward"
    assert second is None
    assert second_reason == "duplicate_message_id"


def test_duplicate_coach_response_is_dropped(secure_files):
    relay = _relay(secure_files)

    assert relay.reply_text(200, {"text": "answer"}) == "answer"
    assert relay.reply_text(200, {"text": "answer", "duplicate": True}) is None
    assert relay.reply_text(401, {"text": "bad bearer"}) is None
    assert relay.reply_text(422, {"text": "bad body"}) is None
    assert relay.reply_text(500, {"text": "failure"}) is None


class _FakeContent:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    async def read(self, limit):
        return self._body[:limit]


class _FakeResponse:
    def __init__(self, status, payload):
        self.status = status
        self.content = _FakeContent(payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _adapter_for_relay(secure_files, responses):
    adapter = WhatsAppAdapter.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter._coach_inbound = _relay(secure_files)
    adapter._coach_inbound_lock = asyncio.Lock()
    adapter._allow_from = {"andres@lid"}
    adapter._http_session = _FakeSession(responses)
    adapter._send_coach_reply_verbatim = AsyncMock(return_value=True)
    return adapter


@pytest.mark.asyncio
async def test_adapter_posts_authenticated_payload_and_relays_200_text_verbatim(secure_files):
    adapter = _adapter_for_relay(
        secure_files,
        [_FakeResponse(200, {"text": "**Do this exactly**"})],
    )

    await adapter._handle_coach_inbound(_message())

    assert len(adapter._http_session.calls) == 1
    url, kwargs = adapter._http_session.calls[0]
    assert url == "https://coach.example/api/chat/inbound"
    assert kwargs["json"]["external_id"] == "wamid-001"
    assert kwargs["headers"] == {"Authorization": "Bearer shared-secret"}
    assert kwargs["timeout"].total == 185
    adapter._send_coach_reply_verbatim.assert_awaited_once_with("**Do this exactly**")


@pytest.mark.asyncio
async def test_adapter_drops_duplicate_response_without_whatsapp_reply(secure_files):
    adapter = _adapter_for_relay(
        secure_files,
        [_FakeResponse(200, {"text": "same", "duplicate": True})],
    )

    await adapter._handle_coach_inbound(_message())

    adapter._send_coach_reply_verbatim.assert_not_awaited()


@pytest.mark.asyncio
async def test_adapter_does_not_retry_timeout(secure_files):
    adapter = _adapter_for_relay(secure_files, [asyncio.TimeoutError()])

    await adapter._handle_coach_inbound(_message())

    assert len(adapter._http_session.calls) == 1
    adapter._send_coach_reply_verbatim.assert_not_awaited()


@pytest.mark.asyncio
async def test_verbatim_reply_bypasses_markdown_formatter_and_tracks_sent_ids(secure_files):
    adapter = WhatsAppAdapter.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter._coach_inbound = _relay(secure_files)
    adapter._http_session = _FakeSession(
        [_FakeResponse(200, {"messageId": "sent-last", "messageIds": ["sent-first", "sent-last"]})]
    )
    adapter._bridge_port = 3010

    result = await adapter._send_coach_reply_verbatim("**literal markdown**")

    assert result is True
    url, kwargs = adapter._http_session.calls[0]
    assert url == "http://127.0.0.1:3010/send"
    assert kwargs["json"] == {
        "chatId": "120000000000000000@g.us",
        "message": "**literal markdown**",
    }
    assert adapter._coach_inbound.prepare(
        _message(messageId="sent-last"), sender_allowed=lambda _: True
    )[1] == "sent_echo"
