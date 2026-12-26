"""Start the bot: python -m coffeebot"""
from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

from .brain import Brain
from .config import DATA, MODELS, ConfigError, load_personality, load_settings, voice_files
from .controller import Controller
from .memory import Memory
from .ui import CoffeebotApp
from .voice import Voice


def log_file(path: Path) -> Callable[[str], None]:
    """Keeps the on-screen log after the bot stops. At most about 3 MB."""
    logging.raiseExceptions = False  # a full disk shouldn't scribble over the screen
    path.parent.mkdir(exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    return lambda message: handler.handle(logging.LogRecord("coffeebot", logging.INFO, "", 0, message, None, None))


def main() -> int:
    parser = argparse.ArgumentParser(prog="coffeebot", description=__doc__)
    parser.add_argument("--text", action="store_true", help="type instead of talking; no camera or microphone")
    parser.add_argument("--no-camera", action="store_true", help="run without a camera")
    parser.add_argument("--mute", action="store_true", help="start muted, with captions only")
    parser.add_argument("--demo", action="store_true", help="use canned lines instead of Claude (no API credits)")
    args = parser.parse_args()

    try:
        settings, personality = load_settings(), load_personality()
    except ConfigError as e:
        print(f"Problem in a settings file:\n  {e}", file=sys.stderr)
        return 1
    needed = voice_files(personality) + ([] if args.text or args.no_camera else ["yolox_s.onnx"])
    if missing := [f for f in needed if not (MODELS / f).exists()]:
        print(f"Missing models: {', '.join(missing)}\nRun: python scripts/setup_models.py", file=sys.stderr)
        return 1

    memory = Memory(":memory:" if args.demo else DATA / "memory.db")
    brain_class = Brain
    if args.demo:
        from .demo import DemoBrain as brain_class
    brain = brain_class(personality, settings, memory)
    voice = Voice(personality, settings.speaker)
    voice.muted = args.mute
    bot = Controller(settings, personality, brain, voice, memory,
                     always_addressed=args.text, reload=load_personality,
                     save_log=log_file(DATA / "coffeebot.log"))
    voice._log = brain.log = bot.on_log
    if not args.text:
        from .hearing import Microphone

        bot.microphone = Microphone(settings, personality, bot.on_heard,
                                    lambda m: bot.on_problem("microphone", m), bot.on_log)
        if not args.no_camera:
            from .vision import Camera

            bot.camera = Camera(settings, bot.on_sight, lambda m: bot.on_problem("camera", m))
    CoffeebotApp(bot, typing=args.text).run()
    memory.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
