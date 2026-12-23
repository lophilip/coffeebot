"""Checks the url and api_key in settings.ini with one tiny real request (well under a cent).

Run it by itself, either way:
    coffee_env/bin/python tests/test_api_key.py
    coffee_env/bin/pytest -m api
A normal pytest run skips it, so the other tests never spend money.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import anthropic  # noqa: E402

from coffeebot.config import load_settings  # noqa: E402

pytestmark = pytest.mark.api


def ask() -> str:
    s = load_settings()
    client = anthropic.Anthropic(api_key=s.api_key, base_url=s.url, max_retries=0, timeout=30)
    print(f"url:   {client.base_url}")
    print(f"key:   {'from settings.ini' if s.api_key else 'none in settings.ini, using the environment or sign-in'}")
    print(f"model: {s.vision_model}")
    reply = client.messages.create(
        model=s.vision_model, max_tokens=500, output_config={"effort": "low"},
        messages=[{"role": "user", "content": "Reply with exactly: the key works"}])
    return "".join(b.text for b in reply.content if b.type == "text")


def test_api_key():
    assert ask().strip()


if __name__ == "__main__":
    try:
        print("reply:", ask())
        print("OK")
    except anthropic.AuthenticationError:
        sys.exit("FAILED: the key was rejected. Check api_key in settings.ini.")
    except anthropic.APIConnectionError as e:
        sys.exit(f"FAILED: couldn't reach the url ({e}). Check url in settings.ini.")
    except anthropic.APIStatusError as e:
        sys.exit(f"FAILED: error {e.status_code}: {e.message}")
