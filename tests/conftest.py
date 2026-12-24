import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffeebot.brain import MachineLocation, Notes, Scene  # noqa: E402
from coffeebot.config import load_personality, load_settings  # noqa: E402
from coffeebot.memory import Memory  # noqa: E402
from coffeebot.vision import Sight  # noqa: E402


@pytest.fixture
def personality():
    return load_personality()


@pytest.fixture
def settings():
    # Never use the owner's real key in a test, and don't depend on the linger time they prefer.
    return replace(load_settings(), api_key=None, linger_seconds=2)


@pytest.fixture
def memory():
    m = Memory(":memory:")
    yield m
    m.close()


class FakeConversation:
    def __init__(self, brain):
        self.brain = brain

    async def reply(self, message):
        self.brain.messages.append(message)
        if self.brain.gate:
            await self.brain.gate.wait()
        if self.brain.error:
            raise self.brain.error
        yield "Fine."
        yield "Whatever."


class FakeBrain:
    """Claude, minus Claude."""

    def __init__(self):
        self.messages, self.transcripts = [], []
        self.scene = Scene(making_coffee="unsure", holding_mug=False, description="Standing there.", room="")
        self.location = MachineLocation(found=False, left=0, top=0, right=0, bottom=0)
        self.notes = Notes(summary="Dave likes tea.", names=["Dave"], gave_up_coffee=False)
        self.error = self.gate = None
        self.checks = 0
        self.pictures = []  # (around the machine, whole room or None) for each check

    def start_conversation(self):
        return FakeConversation(self)

    async def check_scene(self, jpeg, room=None):
        self.checks += 1
        self.pictures.append((jpeg, room))
        if self.error:
            raise self.error
        return self.scene

    async def locate_machine(self, jpeg):
        return self.location

    async def write_notes(self, transcript):
        self.transcripts.append(transcript)
        return self.notes


class FakeVoice:
    muted = False

    def __init__(self):
        self.said, self.sighs = [], 0

    async def load(self): ...

    async def say(self, sentences, on_sentence, sigh_chance=0.0):
        async for s in sentences:
            on_sentence(s)
            self.said.append(s)

    async def sigh(self):
        self.sighs += 1

    def hush(self): ...

    def close(self): ...


class FakeDevice:
    machine = None
    paused = False
    enabled = True
    busy = False
    level = 0.01
    name = ""

    def start(self): ...

    def stop(self): ...


def sight(person=0.9, near=True, machine=None, cup=False):
    return Sight(np.full((72, 128, 3), 90, np.uint8), person, near, cup, machine)


def pytest_collection_modifyitems(config, items):
    # Real API requests cost money: run them only when asked for with -m api.
    if "api" not in (config.option.markexpr or ""):
        skip = pytest.mark.skip(reason="real API request; run with -m api")
        for item in items:
            if "api" in item.keywords:
                item.add_marker(skip)
