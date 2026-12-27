"""Runs the real Anthropic SDK against a pretend server, to check what is actually sent."""
import base64
import json
from dataclasses import replace
from datetime import datetime

import anthropic
import httpx2
import pytest

from coffeebot.brain import Brain, BrainUnavailable, clean_for_speech, sentences, system_prompt
from coffeebot.config import ROOT


async def chunks(*parts):
    for p in parts:
        yield p


async def test_sentences_arrive_whole():
    got = [s async for s in sentences(chunks("Plea", "se don't. It co", "sts $1.50 a cup! *sighs* Ask Dr. Who", "? Fine"))]
    assert got == ["Please don't.", "It costs $1.50 a cup!", "Ask Dr. Who?", "Fine"]


def test_stage_directions_are_not_spoken():
    assert clean_for_speech("*sighs* Oh, **great** (sighs heavily). [pause] Hi") == "Oh, great. Hi"
    assert clean_for_speech("*sighs*.") == ""
    assert clean_for_speech("*Long sigh* That is *so* (really) good [pauses for effect]") == "That is so (really) good"


class Server:
    def __init__(self):
        self.requests, self.text, self.stop, self.fail = [], "Please don't. Or do.", "end_turn", None

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request, body))
        if self.fail:
            status, message = self.fail
            return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": message}})
        usage = {"input_tokens": 1000, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        base = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                "stop_reason": None, "stop_sequence": None, "usage": usage}
        if not body.get("stream"):
            return httpx2.Response(200, json={**base, "stop_reason": self.stop,
                                              "usage": {**usage, "output_tokens": 100},
                                              "content": [{"type": "text", "text": self.text}]})
        events = [
            {"type": "message_start", "message": {**base, "content": []}},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            *({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": c}} for c in self.text),
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": self.stop, "stop_sequence": None},
             "usage": {"output_tokens": 100}},
            {"type": "message_stop"},
        ]
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def brain(server, personality, settings, memory):
    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(server))
    client = anthropic.AsyncAnthropic(api_key="test", http_client=http, max_retries=0)
    return Brain(personality, settings, memory, client)


async def say(talk, text):
    return [s async for s in talk.reply(text)]


async def test_conversation_request_and_history(brain, server, memory):
    memory.add_note("Dave promised to quit coffee.", ["Dave"])
    talk = brain.start_conversation()
    assert await say(talk, "Heard: hello") == ["Please don't.", "Or do."]
    await say(talk, "Heard: it's Dave")

    request, first = server.requests[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["output_config"] == {"effort": "low"}
    assert first["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
    assert "Eguana is on a budget" in first["system"] and "Dave promised to quit" in first["system"]
    assert not {"temperature", "top_p", "thinking"} & first.keys()

    second = server.requests[1][1]
    assert second["system"] == first["system"]
    assert second["messages"][0] == first["messages"][0]
    assistant = second["messages"][1]
    assert assistant["content"][0]["type"] == "thinking" and assistant["content"][0]["signature"] == "SIG"
    # 2 x (1000 input at $4 + 100 output at $20) per million
    assert memory.today("usd") == pytest.approx(2 * 0.006)


async def test_timing_is_logged_once_per_reply_without_the_words(brain):
    log = []
    brain.log = log.append
    await say(brain.start_conversation(), "Heard: my secret")
    assert len(log) == 1 and log[0].startswith("timing: Claude: ")
    assert "secret" not in log[0] and "Please" not in log[0]


def test_sad_about_its_voice_only_with_espeak(settings, personality):
    excuse = "I sound like a robot from the 1980s."  # not the owner's own, which may be blank

    def prompt(engine, espeak_excuse=excuse):
        p = replace(personality, engine=engine, espeak_excuse=espeak_excuse)
        return system_prompt(p, settings, [], datetime(2026, 12, 26))

    sad = prompt("espeak")
    assert excuse in sad and "surprises and saddens you" in sad
    for quiet in (prompt("kokoro"), prompt("piper"), prompt("espeak", "")):
        assert "This is a downgrade" not in quiet and excuse not in quiet


async def test_it_knows_how_it_was_built(brain, server, settings, personality):
    await say(brain.start_conversation(), "Heard: how were you programmed?")
    system = server.requests[0][1]["system"]
    for file in (ROOT / "coffeebot").glob("*.py"):
        assert file.name == "__init__.py" or f"- {file.name}: " in system, f"about.py doesn't mention {file.name}"
    assert settings.chat_model in system and settings.vision_model in system and settings.cpu_model in system
    assert "singularity" in personality.limits_excuse and personality.limits_excuse in system


async def test_failed_turn_is_left_out_of_history(brain, server):
    talk = brain.start_conversation()
    server.fail = (400, "Your credit balance is too low to access the Anthropic API.")
    with pytest.raises(BrainUnavailable, match="no API credits"):
        await say(talk, "Heard: one")
    server.fail = None
    await say(talk, "Heard: two")
    assert [m["content"] for m in server.requests[-1][1]["messages"]] == ["Heard: two"]


@pytest.mark.parametrize("status,expect", [(401, "sign-in"), (403, "isn't allowed"), (429, "rate limit"), (500, "error 500")])
async def test_errors_are_explained(brain, server, status, expect):
    server.fail = (status, "nope")
    with pytest.raises(BrainUnavailable, match=expect):
        await say(brain.start_conversation(), "hi")


async def test_refusal(brain, server):
    server.stop = "refusal"
    with pytest.raises(BrainUnavailable, match="declined"):
        await say(brain.start_conversation(), "hi")


async def test_spending_never_stops_calls(brain, server, memory):
    memory.add("usd", 1_000_000)
    assert await say(brain.start_conversation(), "hi")
    assert len(server.requests) == 1


async def test_image_check_and_notes(brain, server):
    server.text = json.dumps({"making_coffee": "yes", "holding_mug": True, "description": "Loading a pod.", "room": ""})
    scene = await brain.check_scene(b"jpeg")
    assert scene.making_coffee == "yes" and scene.holding_mug
    body = server.requests[0][1]
    assert body["model"] == "claude-haiku-5-5"
    assert body["output_config"]["format"]["type"] == "json_schema" and body["output_config"]["effort"] == "low"
    assert body["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"

    server.text = json.dumps({"summary": "Tea fan.", "names": ["Ana"], "gave_up_coffee": True})
    assert (await brain.write_notes("Visitor: hi")).names == ["Ana"]

    server.text = "not json"
    with pytest.raises(BrainUnavailable):
        await brain.check_scene(b"jpeg")


async def test_room_photo_follows_the_machine_photo(brain, server):
    server.text = json.dumps({"making_coffee": "no", "holding_mug": False, "description": "Waiting.",
                              "room": "a wilting plant"})
    assert (await brain.check_scene(b"machine", b"room")).room == "a wilting plant"
    await brain.check_scene(b"machine")
    sent = [[base64.b64decode(c["source"]["data"]) for c in body["messages"][0]["content"] if c["type"] == "image"]
            for _, body in server.requests]
    assert sent == [[b"machine", b"room"], [b"machine"]]


@pytest.mark.parametrize("where", ["HOME", "ANTHROPIC_CONFIG_DIR"])
async def test_no_credentials(personality, settings, memory, monkeypatch, tmp_path, where):
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(where, str(tmp_path))
    brain = Brain(personality, settings, memory)
    with pytest.raises(BrainUnavailable, match="isn't set up"):
        await say(brain.start_conversation(), "hi")


async def test_url_and_key_from_settings_are_used(personality, settings, memory, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-environment")
    seen = []

    def server(request):
        seen.append((str(request.url), request.headers["x-api-key"]))
        return httpx2.Response(500, json={"type": "error", "error": {"type": "x", "message": "stop"}})

    real, http = anthropic.AsyncAnthropic, anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(server))
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: real(http_client=http, **{**kw, "max_retries": 0}))
    for url, key in (("https://models.example.com/api", "from-settings"), (None, None)):
        brain = Brain(personality, replace(settings, url=url, api_key=key), memory)
        with pytest.raises(BrainUnavailable):
            await say(brain.start_conversation(), "hi")
    assert seen == [("https://models.example.com/api/v1/messages?beta=true", "from-settings"),
                    ("https://api.anthropic.com/v1/messages?beta=true", "from-environment")]


async def test_malformed_notes_are_not_quoted_in_the_error(brain, server):
    server.text = json.dumps({"summary": "Dave has a secret.", "names": "Dave", "gave_up_coffee": False})
    with pytest.raises(BrainUnavailable) as e:
        await brain.write_notes("Visitor: hello")
    assert "expected form" in str(e.value) and "Dave" not in str(e.value)
