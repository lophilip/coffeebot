import asyncio
from dataclasses import replace

import cv2
import numpy as np
import pytest
from conftest import FakeBrain, FakeDevice, FakeVoice, sight

from coffeebot.__main__ import log_file
from coffeebot.brain import BrainUnavailable, MachineLocation
from coffeebot.controller import Controller


class World:
    """A controller with a hand-cranked clock."""

    def __init__(self, settings, personality, memory, **changes):
        self.now = 1000.0
        self.brain, self.voice = FakeBrain(), FakeVoice()
        self.camera, self.mic = FakeDevice(), FakeDevice()
        self.bot = Controller(replace(settings, **changes), personality, self.brain, self.voice, memory,
                              self.camera, self.mic, clock=lambda: self.now)
        self.bot._locate_tries = 99  # no searching for the machine unless a test wants it

    async def settle(self):
        for _ in range(30):
            while not self.bot._events.empty():
                handler, args = self.bot._events.get_nowait()
                handler(*args)
            await asyncio.sleep(0)

    async def run(self, seconds, seen=None, step=0.5):
        for _ in range(int(seconds / step)):
            self.now += step
            if seen is not None:
                self.bot._saw(seen)
            self.bot.tick()
            await self.settle()

    async def hear(self, text):
        self.bot._heard(text)
        await self.settle()

    def logged(self, text):
        return any(text in line for line in self.bot.log)


@pytest.fixture
def world(settings, personality, memory):
    return lambda **changes: World(settings, personality, memory, **changes)


NOBODY = sight(person=0, near=False)


async def test_remarks_once_per_visit_after_lingering(world):
    w = world()
    await w.run(2, sight())
    assert w.voice.said == []
    await w.run(1, sight())
    assert w.voice.said == ["Fine.", "Whatever."] and w.brain.messages[0].startswith("[Camera]")
    assert "Standing there." in w.brain.messages[0]
    await w.run(200, sight())
    assert len(w.brain.messages) == 1


async def test_walking_past_is_ignored(world):
    w = world()
    for _ in range(5):
        await w.run(2, sight())
        await w.run(4, NOBODY)
    assert w.voice.said == [] and w.brain.checks == 0


async def test_a_glimpse_gets_no_remark_after_they_have_gone(world):
    w = world()
    await w.run(0.5, sight())
    await w.run(10, NOBODY, step=0.25)
    assert w.voice.said == [] and w.brain.checks == 0


async def test_cooldown_between_visits(world):
    w = world()
    await w.run(6, sight())
    await w.run(10, NOBODY)
    await w.run(10, sight())
    assert len(w.brain.messages) == 1
    await w.run(60, NOBODY)
    await w.run(6, sight())
    assert len(w.brain.messages) == 2


async def test_strict_mode_needs_machine_and_coffee(world):
    w = world(require_coffee_machine=True)
    box = (0.4, 0.4, 0.6, 0.6)
    await w.run(10, sight(machine=box))
    assert w.voice.said == []
    w.brain.scene = w.brain.scene.model_copy(update={"making_coffee": "yes"})
    await w.run(10, sight(machine=None))
    assert w.voice.said == []
    await w.run(10, sight(machine=box))
    assert w.voice.said


def width(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[1]


async def test_whole_room_is_sent_only_with_a_known_machine(world):
    w = world()
    await w.run(5, sight(machine=(0.45, 0.4, 0.55, 0.6)))
    crop, room = w.brain.pictures[0]
    assert width(crop) < width(room) == 128
    w = world()
    await w.run(5, sight())
    crop, room = w.brain.pictures[0]
    assert width(crop) == 128 and room is None


async def test_opening_mentions_the_room_only_if_something_stands_out(world):
    w = world()
    await w.run(6, sight())
    assert "Also in the room" not in w.brain.messages[0]
    w = world()
    w.brain.scene = w.brain.scene.model_copy(update={"room": "a wilting plant"})
    await w.run(6, sight(machine=(0.4, 0.4, 0.6, 0.6)))
    assert "Also in the room: a wilting plant." in w.brain.messages[0]


async def test_coffee_counted_once_and_checks_limited(world, memory):
    w = world(max_checks_per_visit=4)
    await w.run(120, sight())
    assert w.brain.checks == 4 and memory.today("coffee") == 0
    await w.run(10, NOBODY)
    w.brain.scene = w.brain.scene.model_copy(update={"making_coffee": "yes"})
    await w.run(60, sight())
    assert memory.today("coffee") == 1 and w.brain.checks == 5


async def test_overheard_speech_is_never_kept(world):
    w = world()
    await w.hear("my salary is a secret")
    assert w.brain.messages == [] and not w.bot.captions
    assert w.logged("speech ignored") and not w.logged("salary")


async def test_called_by_name_then_chats_then_silence(world, memory):
    w = world()
    await w.hear("hey coffee bot")
    assert w.bot.state == "listening" and w.brain.messages == ["Heard: hey coffee bot"]
    await w.run(10)
    await w.hear("it's Dave")  # the name isn't needed any more
    assert len(w.brain.messages) == 2
    await w.run(14)
    assert w.bot.talk
    await w.run(3)
    assert w.bot.talk is None and w.bot.state == "idle"
    assert "Visitor: it's Dave" in w.brain.transcripts[0] and "coffeebot: Fine. Whatever." in w.brain.transcripts[0]
    assert memory.recent_notes()[0].endswith("[Dave] Dave likes tea.")


async def test_unanswered_remark_is_not_remembered(world):
    w = world()
    await w.run(6, sight())
    await w.run(30, NOBODY)
    assert w.bot.talk is None and w.brain.transcripts == []


async def test_talking_slowly_does_not_time_out(world):
    w = world()
    await w.hear("coffeebot")
    w.mic.busy = True
    await w.run(40)
    assert w.bot.talk
    w.mic.busy = False
    await w.run(16)
    assert w.bot.talk is None


async def test_ends_when_they_leave_but_not_if_never_seen(world):
    w = world()
    await w.run(6, sight())
    assert w.bot.talk
    await w.run(12, NOBODY)
    assert w.logged("they left")
    await w.hear("coffeebot")
    await w.run(12, NOBODY)
    assert w.bot.talk


async def test_goodbye_gets_a_reply_and_shut_up_gets_a_sigh(world):
    w = world()
    await w.hear("coffeebot hello")
    await w.hear("goodbye")
    assert len(w.brain.messages) == 2 and w.bot.talk is None and w.logged("said goodbye")
    await w.hear("coffeebot hello")
    await w.hear("shut up")
    assert len(w.brain.messages) == 3 and w.bot.talk is None and w.voice.sighs == 1


async def test_speech_while_thinking_is_answered_next(world):
    w = world()
    w.brain.gate = asyncio.Event()
    await w.hear("coffeebot")
    assert w.bot.state == "thinking"
    await w.hear("are you")
    await w.hear("there")
    w.brain.gate.set()
    await w.settle()
    assert w.brain.messages == ["Heard: coffeebot", "Heard: are you there"]


async def test_shut_up_while_thinking_cancels_the_reply(world):
    w = world()
    w.brain.gate = asyncio.Event()
    await w.hear("coffeebot")
    await w.hear("be quiet")
    w.brain.gate.set()
    await w.settle()
    assert w.voice.said == [] and w.bot.talk is None and w.bot.state == "idle"


async def test_failure_says_canned_line_and_recovers(world, personality):
    w = world()
    w.brain.error = BrainUnavailable("can't reach Claude")
    await w.run(6, sight())
    assert w.voice.said == [personality.offline] and w.bot.talk is None
    await w.run(30, sight())
    assert len(w.voice.said) == 1  # no nagging about it
    w.brain.error = None
    await w.hear("coffeebot")
    assert w.voice.said[-1] == "Whatever."


async def test_pause_stops_everything(world):
    w = world()
    await w.hear("coffeebot")
    w.bot.toggle_pause()
    await w.run(10, sight())
    await w.hear("coffeebot")
    assert w.bot.state == "paused" and len(w.brain.messages) == 1 and w.camera.paused and w.bot.sight is None
    w.bot.toggle_pause()
    await w.hear("coffeebot")
    assert len(w.brain.messages) == 2


async def test_finds_the_machine(world):
    w = world()
    w.brain.location = MachineLocation(found=True, left=32, top=18, right=64, bottom=36)
    w.bot._locate_tries = 0
    await w.run(1, sight())
    assert w.camera.machine == (0.25, 0.25, 0.5, 0.5)


async def test_camera_failure_is_reported_and_clears(world):
    w = world()
    w.bot._saw(sight())
    w.bot._problem("camera", "camera: gone")
    assert w.bot.sight is None and "camera" in w.bot.problems
    w.bot._problem("camera", None)
    assert not w.bot.problems and w.logged("camera is back")


async def test_shutdown_ends_the_loop_without_a_cancel(world):
    w = world()
    task = asyncio.create_task(w.bot.run())
    await asyncio.sleep(0.01)
    await w.bot.shutdown()
    await asyncio.wait([task], timeout=1)
    assert task.done() and not task.cancelled() and task.exception() is None


async def test_one_bad_event_does_not_stop_the_loop(world):
    w = world()
    task = asyncio.create_task(w.bot.run())
    await asyncio.sleep(0.01)
    w.bot._post(lambda: 1 / 0)
    w.bot.on_heard("coffeebot")
    await asyncio.sleep(0.1)
    assert w.logged("ZeroDivisionError") and w.voice.said and not task.done()
    task.cancel()


async def test_log_file_keeps_events_but_not_speech(settings, personality, memory, tmp_path):
    path = tmp_path / "data" / "coffeebot.log"
    bot = Controller(settings, personality, FakeBrain(), FakeVoice(), memory, save_log=log_file(path))
    bot._heard("my secret is decaf")
    bot._heard("coffeebot, my secret is decaf")
    await asyncio.sleep(0.01)
    saved = path.read_text()
    assert "speech ignored (no name heard)" in saved and "heard my name" in saved
    assert "secret" not in saved and "Whatever" not in saved
    assert len(saved.splitlines()) == len(bot.log)


async def test_total_delay_counts_from_the_end_of_speech(world):
    w = world()
    w.bot._heard("hey coffeebot", w.now - 3)
    await w.settle()
    assert w.logged("timing: total 3.0s from the end of their speech")
