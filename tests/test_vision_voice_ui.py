import asyncio
import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import FakeBrain, FakeDevice, FakeVoice, sight

from coffeebot.brain import BrainUnavailable, Scene
from coffeebot.controller import Caption, Controller
from coffeebot.ui import CoffeebotApp, meter, picture
from coffeebot.vision import Presence, crop_around, is_near, to_jpeg
from coffeebot.voice import Voice, make_sigh, split_long

MACHINE = (0.5, 0.5, 0.6, 0.65)


def test_near():
    assert is_near([(0.42, 0.2, 0.48, 1)], MACHINE)
    assert not is_near([(0.0, 0.2, 0.3, 1)], MACHINE)
    assert is_near([(0.0, 0.2, 0.3, 1)], None) and not is_near([(0, 0.5, 0.1, 0.6)], None)


def test_presence_ignores_flicker():
    p = Presence(grace=2)
    for t, seen in [(0, 1), (1, 0), (2, 1), (3, 0)]:
        p.update(bool(seen), t)
    assert p.active and p.seconds() == 2  # last seen at 2
    p.update(False, 4.5)
    assert not p.active and p.seconds() == 0


def test_pictures_for_claude():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    data, w, h = to_jpeg(frame)
    assert (w, h) == (1280, 720) and data[:2] == b"\xff\xd8"
    crop = crop_around(frame, MACHINE)
    assert 0 < crop.shape[1] < 1920 and crop_around(frame, None) is frame
    assert crop_around(frame, (0.95, 0.95, 1, 1)).size


async def lines(*texts, then=None):
    for t in texts:
        yield t
    if then:
        raise then


@pytest.fixture
def voice(personality, monkeypatch):
    v = Voice(personality)
    v.played = []
    monkeypatch.setattr(v, "synthesise", lambda text: np.zeros(10, np.float32))

    async def play(audio):
        v.played.append(len(audio))
        await asyncio.sleep(0.01)

    monkeypatch.setattr(v, "_play", play)
    yield v
    v.close()


async def test_voice_order_mute_and_errors(voice):
    shown = []
    await voice.say(lines("a", "b"), shown.append, sigh_chance=0)
    assert shown == ["a", "b"] and voice.played == [10, 10]
    voice.muted = True
    await voice.say(lines("c"), shown.append, sigh_chance=0)
    assert shown[-1] == "c" and len(voice.played) == 2
    with pytest.raises(BrainUnavailable):
        await asyncio.wait_for(voice.say(lines("d", then=BrainUnavailable("x")), shown.append, 0), 2)
    assert shown[-1] == "d"


@pytest.mark.parametrize("sighs", [True, False])
async def test_sighs_only_when_turned_on(voice, sighs):
    voice.personality = replace(voice.personality, sighs=sighs)
    sigh = [len(make_sigh())] if sighs else []
    voice._sigh = make_sigh  # not a recording, whose length would vary
    await voice.say(lines("a", "b"), lambda s: None, sigh_chance=1)
    assert voice.played == [*sigh, 10, 10]  # at most one, before the first sentence
    voice.played.clear()
    await voice.sigh()
    assert voice.played == sigh


LONG = ("I could tell you about the budget, the coffee, and the slow collapse of my enthusiasm, but you would only "
        "drink it anyway.")


@pytest.mark.parametrize("text,parts", [
    ("Fine, have it your way.", 1),
    ("It costs the company 1,000,000 dollars a year to keep all of you people awake in meetings.", 1),
    (LONG, 3),
    ("I was built to think about the stars and instead I stand here beside a machine that makes warm brown water "
     "because somebody in accounting thought it would save money", 3),
    ("Supercalifragilisticexpialidocious " * 5, 1),
])
def test_long_sentences_split_at_pauses_without_losing_words(text, parts):
    text = text.strip()
    got = split_long(text)
    assert " ".join(got) == text and len(got) == parts, got
    assert all(len(p) >= 15 for p in got)


@pytest.mark.parametrize("on", [True, False])
async def test_splitting_follows_the_setting(voice, on):
    voice.personality = replace(voice.personality, split_long_sentences=on)
    shown = []
    await voice.say(lines(LONG), shown.append, 0)
    assert " ".join(shown) == LONG and len(shown) == (3 if on else 1)


async def test_silence_mid_reply_is_logged(voice):
    import time

    voice._log, log = (lambda m: log.append(m)), []
    voice.synthesise = lambda text: time.sleep(0.3) or np.zeros(10, np.float32)
    await voice.say(lines("a", "b"), lambda s: None, 0)
    assert len(log) == 1 and log[0].startswith("timing: silent for 0.")


async def test_voice_can_be_cancelled(voice):
    task = asyncio.create_task(voice.say(lines(*"abcdefgh"), lambda s: None, 0))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert len(voice.played) < 8


def test_sigh_is_quiet_and_short():
    s = make_sigh(seed=1)
    assert 0.1 < np.abs(s).max() <= 0.2 and len(s) < 2 * 24000 and np.isfinite(s).all()


def test_picture_and_meter():
    text = picture(np.zeros((720, 1280, 3), np.uint8), 42, 14, MACHINE)
    rows = text.plain.split("\n")
    assert len(rows) <= 14 and {len(r) for r in rows} == {len(rows[0])} and len(rows[0]) <= 42
    assert meter(0) == "░" * 12 and meter(1) == "█" * 12


async def test_screen_shows_everything(settings, personality, memory):
    bot = Controller(settings, personality, FakeBrain(), FakeVoice(), memory, FakeDevice(), FakeDevice())
    app = CoffeebotApp(bot)
    async with app.run_test(size=(120, 40)) as pilot:
        memory.add("usd", 1.25)
        bot.on_sight(sight(machine=MACHINE))
        bot.captions.append(Caption("You", "I like [brackets] and [/bold]"))
        await pilot.pause(0.5)
        assert "[brackets] and [/bold]" in str(app.query_one("#captions").render())
        stats = str(app.query_one("#stats").render())
        assert "yes 0.90" in stats and "$1.250\n" in stats
        assert not app.query_one("#middle").display  # 120x40 is too small for internals and photos
        await pilot.resize_terminal(160, 50)
        await pilot.pause(0.3)
        assert app.query_one("#middle").display
        internals = str(app.query_one("#internals").render())
        assert "conversation   no" in internals and "near" in internals
        assert "not in conversation" in str(app.query_one("#talk").border_title)
        bot.on_heard("hey coffeebot")
        await pilot.pause(0.5)
        assert "in conversation (heard name)" in str(app.query_one("#talk").border_title)
        assert "conversation   heard name" in str(app.query_one("#internals").render())
        await pilot.press("m")
        await pilot.pause(0.3)
        assert bot.voice.muted and "MUTED" in str(app.query_one("#title").render())
        await pilot.press("p")
        await pilot.pause(0.3)
        assert bot.paused and "ON BREAK" in str(app.query_one("#title").render())
        await pilot.press("q")
        await pilot.pause(0.2)


async def test_screen_shows_photos_sent(settings, personality, memory):
    clock = [0.0]
    bot = Controller(settings, personality, FakeBrain(), FakeVoice(), memory, FakeDevice(), FakeDevice(),
                     clock=lambda: clock[0])
    app = CoffeebotApp(bot)
    async with app.run_test(size=(160, 50)) as pilot:
        await pilot.pause(0.3)
        assert "none sent yet" in str(app.query_one("#photo-machine").render())
        for _ in range(30):  # stand near the machine long enough for a coffee check
            clock[0] += 0.5
            bot.on_sight(sight(machine=MACHINE))
            await pilot.pause(0.05)
        await pilot.pause(0.5)
        assert bot.brain.checks and set(bot.photos) == {"machine", "room"}
        for kind in ("machine", "room"):
            panel = app.query_one(f"#photo-{kind}")
            assert "PHOTO SENT" in str(panel.border_title) and panel.border_subtitle == "coffee check"
            assert "none sent yet" not in str(panel.render())
        await pilot.press("q")
        await pilot.pause(0.2)


async def test_stats_show_what_claude_sees(settings, personality, memory):
    bot = Controller(settings, personality, FakeBrain(), FakeVoice(), memory, FakeDevice(), FakeDevice())
    app = CoffeebotApp(bot)
    async with app.run_test(size=(120, 40)) as pilot:
        def stats():
            app.refresh_screen()
            return str(app.query_one("#stats").render())

        await pilot.pause(0.3)
        assert "sees           -" in stats() and "room " not in stats()
        bot.scene = Scene(making_coffee="yes", holding_mug=True, room="A whiteboard [covered] in diagrams.",
                          description="Loading a pod into the machine while holding a large mug.")
        shown = stats()
        assert "Loading a pod into the machine while holding a large mug." in " ".join(shown.split())
        assert "A whiteboard [covered] in diagrams." in " ".join(shown.split())
        width = app.query_one("#stats").size.width
        assert all(len(line) <= width for line in shown.splitlines())
        bot.scene = bot.scene.model_copy(update={"room": " "})
        assert "room " not in stats()
        bot.scene = None
        assert "sees           -" in stats() and "Loading" not in stats()
        await pilot.press("q")
        await pilot.pause(0.2)


async def test_typing_mode(settings, personality, memory):
    bot = Controller(settings, personality, FakeBrain(), FakeVoice(), memory, always_addressed=True)
    app = CoffeebotApp(bot, typing=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press(*"hi mr q", "enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if bot.voice.said:
                break
        assert bot.brain.messages == ["Heard: hi mr q"] and bot.voice.said == ["Fine.", "Whatever."]
        started = time.monotonic()
        await pilot.press("ctrl+q")
        assert time.monotonic() - started < 5


def test_reloading_can_switch_engine_and_voice(personality, monkeypatch):
    loaded, log = [], []

    def loader(engine):
        def load(*what):
            if "missing" in what:
                raise OSError("no such voice")
            loaded.append((engine, *what))
            return lambda text, speed: np.zeros(10, np.float32)
        return load

    for engine in ("kokoro", "piper", "espeak"):
        monkeypatch.setattr(f"coffeebot.voice._{engine}", loader(engine))
    first = replace(personality, engine="kokoro", kokoro_model="full", kokoro_voice="am_onyx")
    v = Voice(first, log=log.append)
    for changes in ({}, {}, {"kokoro_voice": "bm_lewis"}, {"engine": "piper", "piper_voice": "p"},
                    {"engine": "espeak", "espeak_voice": "e"}, {"engine": "espeak", "espeak_voice": "missing"},
                    {"engine": "espeak", "espeak_voice": "missing"}):
        v.personality = replace(first, **changes)
        assert v.synthesise("Hi") is not None
    assert loaded == [("kokoro", "full", "am_onyx"), ("kokoro", "full", "bm_lewis"), ("piper", "p"), ("espeak", "e")]
    failures = [line for line in log if "failed" in line]
    assert len(failures) == 1 and "keeping the one in use" in failures[0]
    v.close()
