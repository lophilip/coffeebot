"""Stands in for Claude, so everything else can be tried without API credits (--demo)."""
from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator

from .brain import Brain, MachineLocation, Notes, Scene

LINES = (
    "Please don't have coffee. It costs the company money. Okay, I've said it. Do what you want.",
    "This is demo mode, so I'm not even thinking right now. You're welcome to notice no difference.",
    "I can explain quantum field theory in forty languages. Anyway, that's the decaf.",
    "I'd argue, but I'm not paid enough. I'm not paid.",
    "Noted. I'll file that with the other things nobody reads.",
)


class DemoConversation:
    def __init__(self, lines):
        self._lines = lines

    async def reply(self, message: str) -> AsyncIterator[str]:
        await asyncio.sleep(0.6)
        for sentence in next(self._lines).split(". "):
            yield sentence.rstrip(".") + "."


class DemoBrain(Brain):
    def __init__(self, personality, settings, memory):
        super().__init__(personality, settings, memory, client=object())
        self._lines = itertools.cycle(LINES)

    def start_conversation(self):
        return DemoConversation(self._lines)

    async def check_scene(self, jpeg: bytes, room: bytes | None = None) -> Scene:
        return Scene(making_coffee="unsure", holding_mug=False, description="Demo mode can't look.", room="")

    async def locate_machine(self, jpeg: bytes) -> MachineLocation:
        return MachineLocation(found=False, left=0, top=0, right=0, bottom=0)

    async def write_notes(self, transcript: str) -> Notes:
        return Notes(summary="Someone tried demo mode.", names=[], gave_up_coffee=False)
