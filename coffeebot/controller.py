"""Decides when to talk. Owns all state, and runs on the asyncio loop.

Worker threads call the on_* methods, which only queue an event. Everything else happens in run().
"""
from __future__ import annotations

import asyncio
import collections
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from .brain import Brain, BrainUnavailable, Conversation, Scene
from .config import ConfigError, Personality, Settings
from .hearing import ending, heard_name
from .memory import Memory
from .vision import Presence, Sight, crop_around, to_jpeg


@dataclass
class Caption:
    who: str  # "You" or the bot's name
    text: str


@dataclass
class Photo:
    """A picture as it was sent to Claude, kept for the screen."""
    frame: object  # numpy image, BGR
    at: float
    why: str


@dataclass
class Talk:
    """The conversation in progress."""
    claude: Conversation
    by_name: bool
    last_activity: float
    seen_someone: bool = False
    spoke_to_us: bool = False
    failed: bool = False
    pending: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


class Controller:
    TICK = 0.25
    MAX_LOCATE_TRIES = 3

    def __init__(self, settings: Settings, personality: Personality, brain: Brain, voice, memory: Memory,
                 camera=None, microphone=None, always_addressed: bool = False,
                 reload: Callable[[], Personality] | None = None, clock: Callable[[], float] = time.monotonic,
                 save_log: Callable[[str], None] = lambda _: None):
        self.settings, self.personality = settings, personality
        self.brain, self.voice, self.memory = brain, voice, memory
        self.camera, self.microphone = camera, microphone
        self._always_addressed = always_addressed  # typed text doesn't need the name
        self._reload, self._clock, self._save_log = reload, clock, save_log
        self._speech_ended: float | None = None  # when the latest thing heard stopped, if it was spoken

        self.state = "idle"
        self.paused = False
        self.sight: Sight | None = None
        self.scene: Scene | None = None
        self.problems: dict[str, str] = {}
        self.captions: collections.deque[Caption] = collections.deque(maxlen=60)
        self.log: collections.deque[str] = collections.deque(maxlen=200)
        self.talk: Talk | None = None
        self.photos: dict[str, Photo] = {}  # "machine" and "room": the last of each sent to Claude

        self._loop: asyncio.AbstractEventLoop | None = None
        self._events: asyncio.Queue = asyncio.Queue()
        self._stopping = False
        self._tasks: set[asyncio.Task] = set()
        self._turn: asyncio.Task | None = None
        self._near = Presence(grace=2.0)
        self._in_view = Presence(grace=settings.leave_seconds)
        self._last_remark = float("-inf")
        self._locate_tries = 0
        self._locating = False
        self._locate_due = 0.0
        self._new_visit()

    # --- called from other threads -------------------------------------------------

    def _post(self, handler: Callable, *args) -> None:
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._events.put_nowait, (handler, args))

    def on_sight(self, sight: Sight) -> None:
        self._post(self._saw, sight)

    def on_heard(self, text: str) -> None:
        self._post(self._heard, text, self.microphone.speech_ended if self.microphone else None)

    def on_problem(self, device: str, message: str | None) -> None:
        self._post(self._problem, device, message)

    def on_log(self, message: str) -> None:
        self._post(self.note, message)

    # --- main loop -----------------------------------------------------------------

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._spawn(self.voice.load())
        if self.camera:
            self.camera.start()
        if self.microphone:
            self.microphone.start()
        self.note("started")
        while not self._stopping:  # cancelling isn't enough: Python 3.10's wait_for can swallow it
            try:
                handler, args = await asyncio.wait_for(self._events.get(), self.TICK)
            except asyncio.TimeoutError:
                handler, args = None, ()
            try:
                if handler:
                    handler(*args)
                self.tick()
            except Exception as e:  # one bad event shouldn't end the day
                self.note(f"internal error: {type(e).__name__}: {str(e)[:100]}")

    async def shutdown(self) -> None:
        self._stopping = True
        if self.camera:
            self.camera.stop()
        if self.microphone:
            self.microphone.stop()
        self._end("shutting down")
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=8)  # let the last notes get saved
        self.voice.close()

    def note(self, message: str) -> None:
        """Log to the screen and the log file. Never pass what anyone said."""
        self.log.append(f"{datetime.now():%H:%M:%S} {message}")
        self._save_log(message)

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (e := task.exception()):
            self.note(f"internal error: {type(e).__name__}: {str(e)[:100]}")

    # --- keys ----------------------------------------------------------------------

    def toggle_mute(self) -> None:
        self.voice.muted = not self.voice.muted
        if self.voice.muted:
            self.voice.hush()
        self.note("muted, captions only" if self.voice.muted else "unmuted")

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        if self.paused:
            self._end("paused")
        if self.camera:
            self.camera.paused = self.paused
        self._near = Presence(self._near.grace)
        self._in_view = Presence(self._in_view.grace)
        self._new_visit()
        self._set_state("paused" if self.paused else "idle")
        self.note("paused, not watching or listening" if self.paused else "resumed")

    def reload(self) -> None:
        if not self._reload:
            return
        try:
            self.personality = self._reload()
        except ConfigError as e:
            self.note(f"not reloaded: {e}")
            return
        self.brain.personality = self.voice.personality = self.personality
        if self.microphone:
            self.microphone.name = self.personality.name
        self._spawn(self.voice.load())  # in case the engine or voice changed
        self.note("personality reloaded, used from the next conversation")

    def find_machine(self) -> None:
        if not self.camera:
            self.note("no camera, so no coffee machine to find")
            return
        self.camera.machine = None
        self._locate_tries, self._locate_due = 0, 0.0
        self.note("looking for the coffee machine")

    # --- events --------------------------------------------------------------------

    def _problem(self, device: str, message: str | None) -> None:
        if message is None:
            if self.problems.pop(device, None):
                self.note(f"{device} is back")
            return
        if self.problems.get(device) != message:
            self.note(message)
        self.problems[device] = message
        if device == "camera":
            self.sight = None

    def _saw(self, sight: Sight) -> None:
        if self.paused:
            return
        now = self._clock()
        had_person = self._in_view.active
        self.sight = sight
        self._near.update(sight.near, now)
        self._in_view.update(sight.person > 0, now)
        if self._in_view.active != had_person:
            self.note("person detected" if not had_person else "nobody in view")
        if self.talk and sight.person > 0:
            self.talk.seen_someone = True

    def _heard(self, text: str, speech_ended: float | None = None) -> None:
        if self.paused:
            return
        self._speech_ended = speech_ended
        if self.talk:
            self._hear_in_conversation(text)
        elif self._always_addressed or heard_name(
            text, self.personality.name, self.personality.aliases, self.settings.name_match
        ):
            self.note("heard my name")
            self._begin(by_name=True)
            self._hear_in_conversation(text)
        else:
            self.note("speech ignored (no name heard)")  # never log what was said

    def _hear_in_conversation(self, text: str) -> None:
        talk = self.talk
        talk.last_activity = self._clock()
        talk.spoke_to_us = True
        self.captions.append(Caption("You", text))
        talk.lines.append(f"Visitor: {text}")
        if ending(text) == "quiet":
            self._end("told to be quiet")
            self._spawn(self.voice.sigh())
            return
        talk.pending.append(text)
        self._answer_pending()

    # --- time-based decisions ------------------------------------------------------

    def tick(self) -> None:
        if self.paused:
            return
        now = self._clock()
        self._look_for_machine(now)
        if self.microphone:
            # Deaf while speaking, so it can't answer itself.
            self.microphone.enabled = self.state != "speaking"
        if not self._near.active and self._visit_started:
            self._new_visit()
        if self._near.active:
            self._visit(now)
        if self.talk:
            self._maybe_end(now)
        elif self.state in ("idle", "watching"):
            self._set_state("watching" if self._near.active else "idle")

    def _new_visit(self) -> None:
        self._visit_started = False
        self._checks = 0
        self._check_due = 0.0
        self._checking = False
        self._remarked = False
        self._coffee_counted = False
        self._visit_id = object()  # lets a late answer notice its visitor has gone
        self.scene = None

    def _visit(self, now: float) -> None:
        self._visit_started = True
        s = self.settings
        if self._near.seconds() < s.linger_seconds:
            return
        if (self.sight and not self._checking and not self._coffee_counted
                and self._checks < s.max_checks_per_visit and now >= self._check_due):
            self._checks += 1
            self._checking = True
            self._check_due = now + s.check_interval_seconds
            self._spawn(self._check_scene(self._visit_id, self.sight))
        if self.talk or self._remarked or now - self._last_remark < s.cooldown_seconds:
            return
        if s.require_coffee_machine:
            ready = self.scene is not None and self.scene.making_coffee == "yes" and self.sight \
                and self.sight.machine is not None
        else:
            ready = not self._checking  # wait for the first look, so the remark can mention it
        if ready:
            self._remarked = True
            self._last_remark = now
            self._begin(by_name=False)
            self._start_turn(self._opening())

    def _opening(self) -> str:
        if self.scene is None:
            seen = "Someone is lingering in front of you. You can't tell what they're doing."
        else:
            making = {"yes": "Someone is making coffee.", "no": "Someone is nearby, apparently not making coffee.",
                      "unsure": "Someone is nearby and might be making coffee."}[self.scene.making_coffee]
            seen = f"{making} {self.scene.description}"
        if self.camera and not self.camera.machine:
            seen += " You can't actually see the coffee machine from where you were put."
        count = int(self.memory.today("coffee"))
        message = f"[Camera] {seen} Coffees you've noticed today: {count}. Make your opening remark to them."
        if self.scene and (room := self.scene.room.strip()):
            message += f" Also in the room: {room}. After the coffee remark you may comment on that too, if it's worth it."
        return message

    async def _check_scene(self, visit: object, sight: Sight) -> None:
        scene = None
        try:
            crop = crop_around(sight.frame, sight.machine)
            jpeg, _, _ = to_jpeg(crop, 768)
            # Without a known machine the first picture is already the whole room.
            room = to_jpeg(sight.frame)[0] if sight.machine else None
            now = self._clock()
            if sight.machine:
                self.photos["machine"] = Photo(crop, now, "coffee check")
                self.photos["room"] = Photo(sight.frame, now, "coffee check")
            else:
                self.photos["room"] = Photo(sight.frame, now, "coffee check, no machine")
            scene = await self.brain.check_scene(jpeg, room)
        except BrainUnavailable as e:
            self.note(f"coffee check skipped: {e}")
        if visit is not self._visit_id:
            return
        self._checking = False
        if scene is None:
            return
        self.scene = scene
        self.note(f"making coffee: {scene.making_coffee}")
        if scene.making_coffee == "yes" and not self._coffee_counted:
            self._coffee_counted = True
            self.memory.add("coffee")

    def _look_for_machine(self, now: float) -> None:
        if (not self.camera or self.camera.machine or self._locating or not self.sight
                or self._locate_tries >= self.MAX_LOCATE_TRIES or now < self._locate_due):
            return
        self._locating = True
        self._locate_tries += 1
        self._spawn(self._locate(self.sight))

    async def _locate(self, sight: Sight) -> None:
        try:
            jpeg, w, h = to_jpeg(sight.frame)
            self.photos["room"] = Photo(sight.frame, self._clock(), "finding the Keurig")
            m = await self.brain.locate_machine(jpeg)
            box = (max(m.left / w, 0.0), max(m.top / h, 0.0), min(m.right / w, 1.0), min(m.bottom / h, 1.0))
            if m.found and box[0] < box[2] and box[1] < box[3]:
                self.camera.machine = box
                self.note("found the coffee machine")
            else:
                self.note("can't see a coffee machine, watching for anyone instead")
        except BrainUnavailable as e:
            self.note(f"couldn't look for the coffee machine: {e}")
        finally:
            self._locating = False
            self._locate_due = self._clock() + 60

    # --- for the screen ---------------------------------------------------------------

    def internals(self) -> list[tuple[str, str]]:
        """Decision state as (label, value) rows, so the screen can show why it is or isn't talking."""
        now, s, talk = self._clock(), self.settings, self.talk

        def left(due: float) -> str:
            return f"{due - now:.0f}s" if due > now else "now"

        def yes(flag: bool) -> str:
            return "yes" if flag else "no"

        rows = [("conversation", ("heard name" if talk.by_name else "spoke first") if talk else "no")]
        if talk:
            rows += [
                ("  quiet for", f"{now - talk.last_activity:.0f}s / {s.silence_seconds:.0f}s"),
                ("  they spoke", yes(talk.spoke_to_us)),
                ("  saw someone", yes(talk.seen_someone)),
                ("  waiting", f"{len(talk.pending)} lines"),
                ("  failed", yes(talk.failed)),
            ]
        rows += [
            ("replying", yes(self._busy())),
            ("in view", f"{self._in_view.seconds():.0f}s" if self._in_view.active else "no"),
            ("near", f"{self._near.seconds():.0f}s / {s.linger_seconds:.0f}s" if self._near.active else "no"),
            ("visit", "on" if self._visit_started else "none"),
            ("checks", f"{self._checks}/{s.max_checks_per_visit}"
                       + (" sending" if self._checking else f", next {left(self._check_due)}")),
            ("coffee counted", yes(self._coffee_counted)),
            ("remarked", yes(self._remarked)),
            ("cooldown", left(self._last_remark + s.cooldown_seconds)),
        ]
        if self.camera and not self.camera.machine:
            rows.append(("keurig search", "looking" if self._locating else
                         f"{self._locate_tries}/{self.MAX_LOCATE_TRIES}, next {left(self._locate_due)}"))
        rows += [("tasks", str(len(self._tasks))), ("events queued", str(self._events.qsize()))]
        return rows

    # --- conversation --------------------------------------------------------------

    def _set_state(self, state: str) -> None:
        self.state = state

    def _begin(self, by_name: bool) -> None:
        self.talk = Talk(self.brain.start_conversation(), by_name, self._clock())
        self.talk.seen_someone = self._in_view.active
        self._last_remark = self._clock()  # talking counts, so it doesn't accost someone it just talked to

    def _busy(self) -> bool:
        return self._turn is not None and not self._turn.done()

    def _answer_pending(self) -> None:
        talk = self.talk
        if not talk or self._busy() or not talk.pending:
            return
        text, talk.pending = " ".join(talk.pending), []
        self._start_turn(f"Heard: {text}", last=ending(text) == "goodbye", speech_ended=self._speech_ended)

    def _start_turn(self, message: str, last: bool = False, speech_ended: float | None = None) -> None:
        self._set_state("thinking")
        self._turn = self._spawn(self._run_turn(self.talk, message, last, speech_ended))

    async def _run_turn(self, talk: Talk, message: str, last: bool, speech_ended: float | None) -> None:
        started = self._clock()
        caption: Caption | None = None

        def show(sentence: str) -> None:
            nonlocal caption
            if caption is None:
                self.note(f"first words after {self._clock() - started:.1f}s")
                if speech_ended is not None:
                    self.note(f"timing: total {self._clock() - speech_ended:.1f}s from the end of their speech to the "
                              "first words")
                caption = Caption(self.personality.name, sentence)
                self.captions.append(caption)
            else:
                caption.text += " " + sentence
            self._set_state("speaking")
            if self.microphone:
                self.microphone.enabled = False

        try:
            await self.voice.say(talk.claude.reply(message), show)
        except BrainUnavailable as e:
            self.note(f"no reply: {e}")
            talk.failed = True
            caption = None
            await self.voice.say(_one(self.personality.offline), show, sigh_chance=0)
        finally:
            if caption:
                talk.lines.append(f"{self.personality.name}: {caption.text}")
        if self.talk is not talk:
            return
        talk.last_activity = self._clock()
        self._set_state("listening")
        if talk.failed:
            self._end("can't think")
        elif last and not talk.pending:
            self._end("said goodbye")
        else:
            # Runs after this task is done, so _busy() is false by then.
            self._events.put_nowait((self._answer_pending, ()))

    def _maybe_end(self, now: float) -> None:
        talk = self.talk
        if self._busy() or talk.pending:
            return
        if self.microphone and self.microphone.busy:
            talk.last_activity = now  # they're mid-sentence
        if now - talk.last_activity >= self.settings.silence_seconds:
            self._end("nobody's talking")
        elif (talk.seen_someone and not self._in_view.active and "camera" not in self.problems
              and now - talk.last_activity >= self.settings.leave_seconds):
            self._end("they left")

    def _end(self, why: str) -> None:
        talk, self.talk = self.talk, None
        if not talk:
            return
        if self._busy() and self._turn is not asyncio.current_task():
            self._turn.cancel()
        self._last_remark = self._clock()
        self._set_state("idle")
        self.note(f"conversation over: {why}")
        if talk.spoke_to_us and not talk.failed:
            self._spawn(self._remember(list(talk.lines)))

    async def _remember(self, lines: list[str]) -> None:
        try:
            notes = await self.brain.write_notes("\n".join(lines))
        except BrainUnavailable as e:
            self.note(f"conversation not remembered: {e}")
            return
        self.memory.add_note(notes.summary, notes.names)
        if notes.gave_up_coffee:
            self.memory.add("prevented")
        self.note("conversation remembered")


async def _one(text: str):
    yield text
