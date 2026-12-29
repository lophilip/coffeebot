"""The one terminal screen: camera, conversation, stats and log."""
from __future__ import annotations

import textwrap
import time

import cv2
import numpy as np
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Input, Static

from .controller import Controller

COLOURS = {"idle": "grey62", "watching": "yellow", "thinking": "cyan", "speaking": "green",
           "listening": "magenta", "paused": "red"}


def picture(frame: np.ndarray, columns: int, rows: int, machine=None) -> Text:
    """Draw a frame with half-block characters: two pixels per character cell."""
    h, w = frame.shape[:2]
    scale = min(columns / w, rows * 2 / h)
    cols, lines = max(int(w * scale), 1), max(int(h * scale) // 2, 1)
    small = cv2.resize(frame, (cols, lines * 2), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    if machine:
        x0, y0 = int(machine[0] * cols), int(machine[1] * lines * 2)
        x1, y1 = min(int(machine[2] * cols), cols - 1), min(int(machine[3] * lines * 2), lines * 2 - 1)
        cv2.rectangle(small, (x0, y0), (x1, y1), (255, 170, 0), 1)
    text = Text(no_wrap=True)
    for y in range(lines):
        for x in range(cols):
            top, bottom = small[y * 2, x], small[y * 2 + 1, x]
            text.append("▀", Style(color="#%02x%02x%02x" % tuple(top), bgcolor="#%02x%02x%02x" % tuple(bottom)))
        if y < lines - 1:
            text.append("\n")
    return text


def meter(level: float, width: int = 12) -> str:
    """Microphone level on a decibel scale."""
    db = 20 * np.log10(max(level, 1e-5))
    filled = int(np.clip((db + 60) / 50, 0, 1) * width)
    return "█" * filled + "░" * (width - filled)


class CoffeebotApp(App):
    CSS = """
    #title { height: 1; background: $primary-darken-2; padding: 0 1; }
    #left { width: 44; }
    #camera { height: 16; border: round $primary; }
    #stats { height: 1fr; border: round $primary; padding: 0 1; }
    #middle { width: 36; }
    #internals { height: 1fr; border: round $warning; padding: 0 1; }
    #photo-machine, #photo-room { height: 10; border: round $secondary; }
    #right { width: 1fr; }
    #talk { height: 1fr; border: round $accent; padding: 0 1; }
    #log { height: 9; border: round $primary; padding: 0 1; }
    """
    BINDINGS = [
        Binding("m", "mute", "Mute"), Binding("p", "pause", "Pause"), Binding("r", "reload", "Reload personality"),
        Binding("k", "find", "Find Keurig"), Binding("q", "quit_bot", "Quit"),
        # Letters go into the text box in --text mode, so these work there too.
        Binding("f2", "mute", show=False), Binding("f3", "pause", show=False), Binding("f4", "reload", show=False),
        Binding("ctrl+q", "quit_bot", show=False, priority=True),
    ]

    # Below this window size the middle column (internals and photos) is hidden, to leave room for the rest.
    MIDDLE_MIN_WIDTH = 130
    MIDDLE_MIN_HEIGHT = 44

    def __init__(self, controller: Controller, typing: bool = False):
        super().__init__()
        self.bot = controller
        self._typing = typing
        self._shown: tuple = ()
        self._frame = None
        self._photos: dict[str, object] = {}

    def compose(self) -> ComposeResult:
        yield Static(id="title")
        with Horizontal():
            with Vertical(id="left"):
                yield Static(id="camera")
                yield Static(id="stats")
            with Vertical(id="middle"):
                yield Static(id="internals")
                yield Static(id="photo-machine")
                yield Static(id="photo-room")
            with Vertical(id="right"):
                with VerticalScroll(id="talk"):
                    yield Static(id="captions")
                yield Static(id="log")
        if self._typing:
            yield Input(placeholder="Type to talk, Enter to send. F2 mute, F3 pause, F4 reload, Ctrl+Q to quit")
        yield Footer()

    def on_mount(self) -> None:
        for name, title in (("camera", "CAMERA"), ("stats", "STATS"), ("internals", "INTERNALS"), ("talk", "CONVERSATION"), ("log", "LOG")):
            self.query_one(f"#{name}").border_title = title
        self.query_one("#talk").can_focus = False
        if self._typing:
            self.query_one(Input).focus()
        self.run_worker(self.bot.run(), name="controller")
        self.set_interval(0.15, self.refresh_screen)
        self.refresh_screen()

    def on_resize(self, event) -> None:
        middle = self.query_one("#middle")
        middle.display = event.size.width >= self.MIDDLE_MIN_WIDTH and event.size.height >= self.MIDDLE_MIN_HEIGHT
        self._photos.clear()  # redraw at the new size

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if text := event.value.strip():
            self.bot.on_heard(text)
        event.input.value = ""

    def action_mute(self) -> None:
        self.bot.toggle_mute()

    def action_pause(self) -> None:
        self.bot.toggle_pause()

    def action_reload(self) -> None:
        self.bot.reload()

    def action_find(self) -> None:
        self.bot.find_machine()

    async def action_quit_bot(self) -> None:
        self.query_one("#title", Static).update(Text(" Clocking out..."))
        await self.bot.shutdown()
        self.exit()

    def refresh_screen(self) -> None:
        bot = self.bot
        title = Text(f" {bot.personality.name.upper()}   ", "bold")
        title.append(bot.personality.status[bot.state], f"bold {COLOURS[bot.state]}")
        if bot.voice.muted:
            title.append("   MUTED", "bold red")
        self.query_one("#title", Static).update(title)
        self._draw_camera()
        if self.query_one("#middle").display:
            self.query_one("#internals", Static).update(self._internals())
            for kind in ("machine", "room"):
                self._draw_photo(kind)
        self.query_one("#stats", Static).update(self._stats())
        log = self.query_one("#log", Static)
        rows = max(log.size.height, 1)
        log.update(Text("\n".join(list(bot.log)[-rows:]), "grey70", no_wrap=True, overflow="ellipsis"))
        self._draw_captions()
        self._title_conversation()

    def _draw_camera(self) -> None:
        panel = self.query_one("#camera", Static)
        sight = self.bot.sight
        if self.bot.paused or sight is None:
            reason = "on a break" if self.bot.paused else \
                "no camera" if not self.bot.camera else self.bot.problems.get("camera", "waiting for a picture")
            panel.update(Text(reason, "grey50"))
            self._frame = None
        elif sight.frame is not self._frame and panel.size.width > 0:
            self._frame = sight.frame
            panel.update(picture(sight.frame, panel.size.width, panel.size.height, sight.machine))

    def _draw_photo(self, kind: str) -> None:
        """The last picture of this kind sent to Claude, titled with why and how long ago."""
        panel = self.query_one(f"#photo-{kind}", Static)
        photo = self.bot.photos.get(kind)
        label = "MACHINE PHOTO SENT" if kind == "machine" else "ROOM PHOTO SENT"
        if photo is None:
            panel.border_title = label
            panel.update(Text("none sent yet", "grey50"))
            return
        age = self.bot._clock() - photo.at
        panel.border_title = f"{label} · {age:.0f}s ago"
        panel.border_subtitle = photo.why
        if self._photos.get(kind) is not photo and panel.size.width > 0:
            self._photos[kind] = photo
            panel.update(picture(photo.frame, panel.size.width, panel.size.height))

    def _title_conversation(self) -> None:
        """Say in the conversation box's title whether one is going on, and how to start one if not."""
        talk = self.query_one("#talk")
        if self.bot.talk:
            started = "heard name" if self.bot.talk.by_name else "spoke first"
            talk.border_title = f"CONVERSATION · [bold black on green] in conversation ({started}) [/]"
            talk.border_subtitle = ""
            return
        talk.border_title = "CONVERSATION · [grey62]not in conversation[/]"
        # Flashes: on for 0.75s, off for 0.75s.
        on = int(time.monotonic() / 0.75) % 2 == 0
        name = self.bot.personality.name.replace("[", "")
        talk.border_subtitle = f"[bold yellow]to activate say '{name}'[/]" if on else ""

    def _draw_captions(self) -> None:
        shown = tuple((c.who, c.text) for c in self.bot.captions)
        if shown == self._shown:
            return
        self._shown = shown
        text = Text()
        for who, words in shown:
            text.append(f"{who}: ", "bold magenta" if who == "You" else "bold green")
            text.append(f"{words}\n\n")
        self.query_one("#captions", Static).update(text)
        talk = self.query_one("#talk", VerticalScroll)
        talk.call_after_refresh(talk.scroll_end, animate=False)

    def _internals(self) -> Text:
        text = Text(no_wrap=True, overflow="ellipsis")
        for label, value in self.bot.internals():
            text.append(f"{label:<15}", "grey62")
            highlight = label == "conversation" and value != "no"
            text.append(f"{value}\n", "bold black on green" if highlight else "")
        return text

    def _stats(self) -> Text:
        bot, memory, sight, scene = self.bot, self.bot.memory, self.bot.sight, self.bot.scene
        rows = []
        if bot.camera:
            rows += [
                ("person", f"yes {sight.person:.2f}" if sight and sight.person else "no"),
                ("keurig", "in view" if bot.camera.machine else "not found"),
                ("near it", "yes" if sight and sight.near else "no"),
                ("mug", "yes" if (sight and sight.cup) or (scene and scene.holding_mug) else "no"),
                ("making coffee", scene.making_coffee if scene else "-"),
            ]
        rows += [
            ("coffees today", f"{memory.today('coffee'):.0f}"),
            ("prevented", f"{memory.today('prevented'):.0f}"),
            ("API total", f"${memory.total('usd'):.3f}"),
        ]
        if bot.microphone:
            hearing = bot.microphone.enabled and not bot.paused
            rows.append(("mic", meter(bot.microphone.level) if hearing else "off while speaking"))
        text = Text()
        for label, value in rows:
            text.append(f"{label:<15}", "grey62")
            text.append(f"{value}\n")
        for problem in bot.problems.values():
            text.append(f"! {problem}\n", "red")
        # Last, so a long description can't push anything else out of the box.
        if bot.camera:
            seen = [("sees", scene.description.strip() if scene else "")]
            if scene and scene.room.strip():
                seen.append(("room", scene.room))
            width = max(self.query_one("#stats").size.width, 25)
            indent = " " * 15
            for label, value in seen:
                lines = textwrap.wrap(value, width, initial_indent=indent, subsequent_indent=indent)
                text.append(f"{label:<15}", "grey62")
                text.append("\n".join(lines).strip() or "-")
                text.append("\n")
        return text
