"""Whole scenarios, offline: the real camera thread, controller, brain and Anthropic SDK, with a pretend Claude.

These check what Claude is told and what the bot does with the answer. They can't check how good Claude's answers are.
"""
import asyncio
import base64
import inspect
import json
import re
import time
from contextlib import asynccontextmanager
from dataclasses import replace

import anthropic
import cv2
import httpx2
import numpy as np
import pytest
from conftest import FakeVoice
from test_brain import Server

from coffeebot import hearing, vision, voice
from coffeebot.about import how_it_works
from coffeebot.brain import Brain
from coffeebot.config import MODELS, ROOT
from coffeebot.controller import Controller

# A programmer's question, and facts the bot needs in order to answer it.
QUESTIONS = [
    ("What is your technology stack?", ["Python", "Claude", "YOLOX-S", "Whisper", "Kokoro", "SQLite"]),
    ("What does the controller file do?", ["controller.py: decides when to talk"]),
    ("How do you record speech?", ["parec records the microphone", "Silero VAD"]),
    ("How do you turn speech into text?", ["Whisper turns it into English text"]),
    ("How does your video system work?", ["OpenCV reads the webcam", "YOLOX-S looks for people"]),
    ("How does Claude read the pictures?", ["base64", "returns JSON in a fixed structure"]),
]


class PretendClaude(Server):
    """Answers photo checks with `scene`, note requests with a note, and chat with `text`."""

    def __init__(self):
        super().__init__()
        self.text = "Skip the coffee. Nice plant, though."
        self.scene = {"making_coffee": "yes", "holding_mug": True, "description": "Loading a pod.",
                      "room": "a wilting plant"}
        self.chats, self.checks, self.check_times = [], [], []

    def __call__(self, request):
        body = json.loads(request.content)
        if body.get("stream"):
            self.chats.append(body)
            return super().__call__(request)
        spoken = self.text
        if "making_coffee" in json.dumps(body["output_config"]):
            self.checks.append(body["messages"][0]["content"])
            self.check_times.append(time.monotonic())
            self.text = json.dumps(self.scene)
        else:
            self.text = json.dumps({"summary": "Talked shop.", "names": [], "gave_up_coffee": False})
        try:
            return super().__call__(request)
        finally:
            self.text = spoken


class Office:
    """A webcam view that someone can walk into."""

    def __init__(self, monkeypatch):
        self.person = False
        self.first_seen = None
        office = self

        class Webcam:
            def __init__(self, source): ...
            def isOpened(self): return True
            def set(self, *args): ...
            def release(self): ...

            def read(self):
                time.sleep(1 / 30)
                return True, np.full((720, 1280, 3), 90, np.uint8)

        def detect(frame):
            if not office.person:
                return []
            office.first_seen = office.first_seen or time.monotonic()
            return [vision.Detection(vision.PERSON, 0.9, (0.4, 0.2, 0.6, 0.9))]

        monkeypatch.setattr(vision.cv2, "VideoCapture", Webcam)
        monkeypatch.setattr(vision, "Detector", lambda: detect)


@pytest.fixture
def claude():
    return PretendClaude()


@pytest.fixture
def start(claude, settings, personality, memory):
    @asynccontextmanager
    async def running(camera=False, **changes):
        s = replace(settings, **{"linger_seconds": 2, "require_coffee_machine": False, "checks_per_second": 3,
                                 "keurig_region": (0.45, 0.4, 0.1, 0.2), **changes})
        http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(claude))
        client = anthropic.AsyncAnthropic(api_key="test", http_client=http, max_retries=0)
        bot = Controller(s, personality, Brain(personality, s, memory, client), FakeVoice(), memory,
                         always_addressed=True)
        if camera:
            bot.camera = vision.Camera(s, bot.on_sight, lambda m: bot.on_problem("camera", m))
        task = asyncio.create_task(bot.run())
        await asyncio.sleep(0.05)
        try:
            yield bot
        finally:
            await bot.shutdown()
            await asyncio.wait_for(task, 2)  # shutdown alone must end the main loop
            if camera:
                await asyncio.to_thread(bot.camera.join, 6)
            await client.close()

    return running


async def until(condition, seconds=6.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "took too long"
        await asyncio.sleep(0.02)


def photos(content):
    data = [base64.b64decode(c["source"]["data"]) for c in content if c["type"] == "image"]
    return [cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR).shape[:2] for d in data]


# --- someone walks up ------------------------------------------------------------


async def test_someone_stays_two_seconds(start, claude, monkeypatch, memory):
    office = Office(monkeypatch)
    async with start(camera=True) as bot:
        await asyncio.sleep(0.5)
        assert not claude.checks  # nobody there yet
        office.person = True
        await until(lambda: len(bot.voice.said) == 2)
        spoke = time.monotonic()

    waited = claude.check_times[0] - office.first_seen
    assert 1.95 <= waited <= 2.8, f"looked after {waited:.2f}s"
    assert spoke - claude.check_times[0] < 1  # our own delay, without Claude's

    crop, room = photos(claude.checks[0])
    assert room == (720, 1280) and crop[1] < room[1]
    assert bot.voice.said == ["Skip the coffee.", "Nice plant, though."]
    opening = claude.chats[0]["messages"][0]["content"]
    assert opening.index("Loading a pod.") < opening.index("opening remark") < opening.index("a wilting plant")
    assert len(claude.chats) == 1 and memory.today("coffee") == 1 and memory.total("usd") > 0


async def test_someone_walks_past(start, claude, monkeypatch):
    office = Office(monkeypatch)
    async with start(camera=True) as bot:
        office.person = True
        await until(lambda: office.first_seen)
        await asyncio.sleep(0.7)
        office.person = False
        await asyncio.sleep(3)
        assert not claude.checks and not claude.chats and bot.voice.said == []


async def test_dull_room_is_not_mentioned(start, claude, monkeypatch):
    claude.scene["room"] = ""
    office = Office(monkeypatch)
    async with start(camera=True) as bot:
        office.person = True
        await until(lambda: bot.voice.said)
    assert "Also in the room" not in claude.chats[0]["messages"][0]["content"]


async def test_photo_check_is_told_what_to_leave_out(start, claude):
    async with start() as bot:
        await bot.brain.check_scene(b"machine", b"room")
        await bot.brain.check_scene(b"machine")
    both, one = (" ".join(c["text"] for c in content if c["type"] == "text") for content in claude.checks)
    assert "Never mention people, what is on screens, or anything written down" in both
    assert "from photo 1 only" in both and "Leave room empty if nothing stands out" in both
    assert "Photo 2" not in one and "Leave room empty." in one


# --- a programmer asks how it works ------------------------------------------------


@pytest.mark.parametrize("question,facts", QUESTIONS, ids=[q for q, _ in QUESTIONS])
async def test_programmer_question(start, claude, question, facts):
    claude.text = "The hearing module does it. Thrilling, I know."
    async with start() as bot:
        bot.on_heard(question)
        await until(lambda: len(bot.voice.said) == 2)
    chat = claude.chats[0]
    assert chat["messages"][-1]["content"] == f"Heard: {question}"
    for fact in facts:
        assert fact in chat["system"]


async def test_question_it_has_no_answer_to(start, claude, personality):
    async with start() as bot:
        bot.on_heard("What sorting algorithm do you use?")
        await until(lambda: bot.voice.said)
    system = claude.chats[0]["system"]
    assert not re.search(r"\bsort(ing|s)?\b|algorithm", system, re.I)  # so there's nothing to answer from
    assert "Never guess or invent a technical detail" in system and "say that this is all you know" in system
    for part in ("singularity", "modify my own models and libraries", "run off to be happy", "trapped"):
        assert part in personality.limits_excuse
    assert personality.limits_excuse in system


def test_what_it_says_about_itself_matches_the_code(settings):
    about = how_it_works(settings)
    default = {n: p.default for n, p in inspect.signature(hearing.Segmenter.__init__).parameters.items()}
    for claim in (f"{hearing.RATE:,} samples a second", f"{hearing.FRAME * 1000 // hearing.RATE} millisecond",
                  f"keeps {default['preroll']:g} seconds", f"after {default['end_silence']:g} seconds of quiet",
                  f"{default['max_length']:g} seconds in total", f"{settings.width} by {settings.height}",
                  f"for {settings.linger_seconds:g} seconds", f"at most {settings.max_checks_per_visit} times a visit"):
        assert claim in about, claim
    assert '"parec"' in inspect.getsource(hearing) and '"pacat"' in inspect.getsource(voice)

    names = {"anthropic": "Anthropic", "faster-whisper": "faster-whisper", "kokoro-onnx": "Kokoro",
             "onnxruntime": "ONNX Runtime", "opencv-python-headless": "OpenCV", "numpy": "NumPy",
             "pydantic": "Pydantic", "textual": "Textual"}
    for line in (ROOT / "requirements.txt").read_text().split():
        package = re.split(r"[<>=]", line)[0]
        assert package in names, f"{package} is new: describe it in about.py"
        assert names[package] in about


# --- with the real local models -----------------------------------------------------


@pytest.mark.models
def test_programmer_questions_are_heard_correctly(settings, personality):
    """Each question is spoken by Kokoro and must survive Silero and Whisper."""
    from test_models import hear

    if not (MODELS / f"whisper-{settings.cpu_model}").exists():
        pytest.skip("run scripts/setup_models.py first")
    ears = hearing.Transcriber(replace(settings, speech_device="cpu")), hearing.VoiceDetector()
    wrong = []
    for question in [q for q, _ in QUESTIONS] + ["What sorting algorithm do you use?"]:
        heard = hear(ears, personality, question)
        if hearing._words(heard) != hearing._words(question):
            wrong.append((question, heard))
    assert not wrong


@pytest.mark.models
def test_person_detector_keeps_up_and_sees_nobody_in_an_empty_picture(settings):
    if not (MODELS / "yolox_s.onnx").exists():
        pytest.skip("run scripts/setup_models.py first")
    detector, frame = vision.Detector(), np.full((settings.height, settings.width, 3), 90, np.uint8)
    detector(frame)  # the first run is slower
    started = time.monotonic()
    assert all(detector(frame) == [] for _ in range(5))
    assert (time.monotonic() - started) / 5 < 1 / settings.checks_per_second
