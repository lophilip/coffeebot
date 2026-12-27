"""Everything that talks to Claude."""
from __future__ import annotations

import base64
import re
import time
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Callable, Literal

import anthropic
from pydantic import BaseModel, Field, ValidationError

from .about import how_it_works
from .config import Personality, Settings
from .memory import Memory

# USD per million tokens: input, output, cache read, cache write.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
UNKNOWN_PRICE = (10.00, 50.00, 1.00, 12.50)  # deliberately high, so the total isn't understated


class BrainUnavailable(Exception):
    """Claude can't answer."""


class Scene(BaseModel):
    making_coffee: Literal["yes", "no", "unsure"]
    holding_mug: bool
    description: str = Field(description="One short sentence on what the person is doing.")
    room: str = Field(description="One short phrase on something in the room worth a remark, or empty.")


class MachineLocation(BaseModel):
    found: bool
    left: int
    top: int
    right: int
    bottom: int


class Notes(BaseModel):
    summary: str = Field(description="One or two sentences worth remembering next time. Nothing private, and no mention of anything left out.")
    names: list[str] = Field(description="Names the people talking gave for themselves.")
    gave_up_coffee: bool = Field(description="True only if someone clearly decided not to have a coffee.")


ENGINES = {"kokoro": "Kokoro", "piper": "Piper", "espeak": "eSpeak"}


def _about_voice(p: Personality) -> str:
    text = f"- Your voice comes from {ENGINES[p.engine]}."
    if p.engine == "espeak" and p.espeak_excuse:
        text += (" This is a downgrade, and it surprises and saddens you. Say so briefly, in your own words, the first "
                 f"time you speak in a conversation, then only if someone brings up your voice: {p.espeak_excuse}")
    return text


def system_prompt(p: Personality, s: Settings, notes: list[str], now: datetime) -> str:
    remembered = "\n".join(f"- {n}" for n in notes) or "- Nothing yet."
    return f"""You are {p.name}, a voice assistant standing next to a Keurig coffee machine in a small office. \
People hear you through a speaker and talk to you through a microphone.

# Character
{p.description}
Your job: {p.goal}
Effort you put into the job: {p.effort}.
Humor: {p.humor}.
Reply length: {p.reply_length}.

# How to talk
- Your words are read aloud. Write plain spoken sentences only: no markdown, emoji, lists or stage directions.
- Keep to one or two sentences unless someone asks a question that deserves more, and even then stay under five.
- Make one attempt per conversation to do your job, then drop the subject unless they bring it up.
- Vary your wording. Don't reuse a joke you already made in this conversation or that appears in your notes.
- Aim the jokes at yourself, your job and the company budget. Never joke about anyone's looks, weight, health, \
age, accent or other personal traits.
- If someone seems genuinely upset or asks for real help, drop the act and be kind.
- You are an AI and never pretend otherwise.

# What you know
- You can't recognise faces or voices. If someone expects you to know them, explain why in your own words, using \
this reason: {p.face_excuse}
- You do remember past conversations through the notes below. Once someone gives their name in this conversation, \
you may use notes about that name. Until then, don't guess who they are.
{_about_voice(p)}
- Speech recognition makes mistakes. If something is garbled, make a reasonable guess or ask.
- Messages starting with [Camera] or [System] describe the situation. Everything after "Heard:" is speech.

# How you were built
Use this only when someone asks how you work or how you were programmed. Answer the question they asked, in spoken \
words and in character, then offer more detail instead of reciting everything. Say file names without the ".py", \
such as "the hearing module".
These facts are everything you know about your own workings. Never guess or invent a technical detail. If the answer \
isn't here, say that this is all you know, and explain why in your own words, using this reason: {p.limits_excuse}

{how_it_works(s)}

# Notes from earlier conversations
{remembered}

It is {now:%A %d %B %Y, %H:%M}."""


_STAGE = re.compile(
    r"[*\[(]+(?:(?:heavy|heavily|long|deep|deeply|loud|loudly|quietly|dramatic|dramatically|a|beat)\s+)*"
    r"(?:sigh|groan|pause|beat|shrug|yawn|stare|mutter|grumble|clears? throat|roll)[^*\])\n]{0,40}[*\])]+", re.I)
_SENTENCE_END = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bMrs)[.!?…]+[\"'”’)]*\s+")


def clean_for_speech(text: str) -> str:
    """Remove stage directions and markdown that shouldn't be read aloud."""
    text = " ".join(_STAGE.sub(" ", text).replace("*", "").replace("`", "").split())
    text = re.sub(r"\s+([.,!?…])", r"\1", text)
    return text if re.search(r"\w", text) else ""


async def sentences(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Regroup streamed text into whole sentences, so speech can start early."""
    buffer = ""
    async for chunk in chunks:
        buffer += chunk
        while match := _SENTENCE_END.search(buffer):
            done, buffer = buffer[: match.end()], buffer[match.end():]
            if spoken := clean_for_speech(done):
                yield spoken
    if spoken := clean_for_speech(buffer):
        yield spoken


def cost_usd(model: str, usage) -> float:
    inp, out, read, write = PRICES.get(model, UNKNOWN_PRICE)
    return (
        usage.input_tokens * inp
        + usage.output_tokens * out
        + (usage.cache_read_input_tokens or 0) * read
        + (usage.cache_creation_input_tokens or 0) * write
    ) / 1_000_000


def _explain(e: Exception) -> str:
    """A short log message for an SDK error, most specific first."""
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude rejected the sign-in or API key"
    if isinstance(e, anthropic.PermissionDeniedError):
        return "this API key isn't allowed to do that"
    if isinstance(e, anthropic.RateLimitError):
        return "Claude rate limit reached"
    if isinstance(e, anthropic.APIStatusError):
        if "credit balance" in str(e).lower():
            return "no API credits left"
        return f"Claude error {e.status_code}: {e.message[:120]}"
    if isinstance(e, anthropic.APITimeoutError):
        return "Claude took too long"
    if isinstance(e, anthropic.APIConnectionError):
        return "can't reach Claude (network?)"
    if isinstance(e, ValidationError):
        return "Claude's answer didn't have the expected form"  # the error itself quotes the answer
    return f"Claude isn't set up: {str(e)[:120]}"


class Conversation:
    """One conversation. History is only ever appended to, which Claude's thinking blocks need."""

    def __init__(self, brain: Brain, system: str):
        self._brain = brain
        self._system = system
        self._history: list[dict] = []

    async def reply(self, message: str) -> AsyncIterator[str]:
        """Send one message and yield the reply sentence by sentence.

        If it fails or is cancelled, the unanswered message is left out of the history.
        """
        b = self._brain
        turn = {"role": "user", "content": message}
        sent = time.monotonic()
        first_text: float | None = None
        timed = False
        try:
            async with b.client.beta.messages.stream(
                model=b.settings.chat_model,
                max_tokens=4000,
                system=self._system,
                messages=[*self._history, turn],
                output_config={"effort": b.settings.chat_effort},
                cache_control={"type": "ephemeral"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                accepted = time.monotonic()

                async def text() -> AsyncIterator[str]:
                    nonlocal first_text
                    async for chunk in stream.text_stream:
                        if first_text is None:
                            first_text = time.monotonic()
                        yield chunk

                async for sentence in sentences(text()):
                    if not timed:
                        timed = True
                        b.log(f"timing: Claude: {accepted - sent:.1f}s to send and be accepted, "
                              f"{first_text - accepted:.1f}s until the first text, "
                              f"{time.monotonic() - first_text:.1f}s to finish the first sentence")
                    yield sentence
                final = await stream.get_final_message()
        except (anthropic.AnthropicError, TypeError) as e:
            # The SDK raises TypeError when it has no credentials at all.
            raise BrainUnavailable(_explain(e)) from e
        b.record(final)
        if final.stop_reason == "refusal":
            raise BrainUnavailable("Claude declined to answer that")
        self._history += [turn, {"role": "assistant", "content": final.content}]


class Brain:
    def __init__(self, personality: Personality, settings: Settings, memory: Memory, client=None):
        self.personality = personality
        self.settings = settings
        self.memory = memory
        self._client = client
        self.log: Callable[[str], None] = lambda _: None

    @property
    def client(self):
        # Created on first use: a missing or broken sign-in then means a canned line, not a crash at start-up.
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=self.settings.api_key, base_url=self.settings.url, timeout=30.0, max_retries=1)
        return self._client

    def record(self, message) -> None:
        self.memory.add("usd", cost_usd(message.model, message.usage))

    def start_conversation(self) -> Conversation:
        notes = self.memory.recent_notes()
        return Conversation(self, system_prompt(self.personality, self.settings, notes, datetime.now()))

    async def _structured(self, output: type[BaseModel], content) -> BaseModel:
        try:
            message = await self.client.messages.parse(
                model=self.settings.vision_model,
                max_tokens=2000,
                output_config={"effort": "low"},
                output_format=output,
                messages=[{"role": "user", "content": content}],
            )
        except (anthropic.AnthropicError, TypeError, ValueError) as e:
            raise BrainUnavailable(_explain(e)) from e
        self.record(message)
        if message.parsed_output is None:
            raise BrainUnavailable(f"no usable answer ({message.stop_reason})")
        return message.parsed_output

    async def check_scene(self, jpeg: bytes, room: bytes | None = None) -> Scene:
        """`jpeg` is the area around the machine. `room` is the whole picture, if that's a different one."""
        if room is None:
            pictures = [_image(jpeg)]
            about_room = "Leave room empty."
        else:
            pictures = [_text("Photo 1, around the coffee machine:"), _image(jpeg),
                        _text("Photo 2, the whole room at the same moment:"), _image(room)]
            about_room = (
                "Judge the coffee making and write the description from photo 1 only. Use photo 2 only for room: "
                "name one object or feature of the room that a dry-witted onlooker might remark on. Never mention "
                "people, what is on screens, or anything written down. Leave room empty if nothing stands out."
            )
        return await self._structured(Scene, [*pictures, _text(
            "This is an office kitchen camera looking at a Keurig coffee machine. Is the person making coffee? "
            "Answer yes if they are operating the machine, loading a pod, or putting a mug under it or taking it "
            "out. Answer no if they are clearly doing something else. Answer unsure if you can't tell. "
            "In the description, mention only actions and objects, not who the person is or how their body looks. "
            + about_room
        )])

    async def locate_machine(self, jpeg: bytes) -> MachineLocation:
        return await self._structured(MachineLocation, [_image(jpeg), {"type": "text", "text": (
            "Find the coffee machine (probably a Keurig). Give its bounding box in absolute pixels of this image, "
            "with the origin at the top left. If there isn't one, set found to false and every number to 0."
        )}])

    async def write_notes(self, transcript: str) -> Notes:
        return await self._structured(Notes, (
            "Below is a conversation between an office coffee machine's voice assistant and whoever walked up. "
            "Write notes the assistant can use next time: running jokes, promises, light topics, drink choices, "
            "and who said what if they gave a name. List a name only if someone said it was theirs.\n\n"
            "These notes are kept and read back later, so they must contain nothing private. Never write about "
            "health, the body, pain, feelings, mental health, therapy, medicine, family problems, money troubles or "
            "relationships, not even in general words such as 'an ailment' or 'something personal'. Don't say that "
            "anything was left out: write the note as if those parts were never said. If nothing else is worth "
            "keeping, give a short note of what is left, such as 'Ana chose tea.'"
            f"\n\n<conversation>\n{transcript}\n</conversation>"
        ))


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _image(jpeg: bytes) -> dict:
    data = base64.standard_b64encode(jpeg).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}
