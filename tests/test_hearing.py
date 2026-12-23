import numpy as np
import pytest

from coffeebot.hearing import FRAME, Segmenter, ending, heard_name

ALIASES = ("coffee pot", "coffee bought")


@pytest.mark.parametrize("text,expected", [
    ("Hey Coffeebot, what's up?", True),
    ("coffee bot are you there", True),
    ("Coffee bots, hello", True),
    ("is the coffee pot broken", True),
    ("I want a coffee", False),
    ("coffee, please", False),
    ("this robot is great", False),
    ("the coffee is good but cold", False),
    ("", False),
])
def test_default_name(text, expected):
    assert heard_name(text, "coffeebot", ALIASES) is expected


def test_other_names():
    assert heard_name("okay Bob", "Bob") and not heard_name("a good job", "Bob")
    assert heard_name("hello Grumpy Gus!", "Grumpy Gus")
    assert heard_name("hey marvyn", "marvin", threshold=0.8)


@pytest.mark.parametrize("text,expected", [
    ("Shut up!", "quiet"), ("oh please be quiet", "quiet"), ("Goodbye.", "goodbye"), ("okay bye", "goodbye"),
    ("see you later coffeebot", "goodbye"), ("buy me a coffee", None),
    ("my boss told me to shut up in the meeting this morning", None),
])
def test_endings(text, expected):
    assert ending(text) == expected


def feed(seg, pattern):
    out = []
    for probability, count in pattern:
        for _ in range(count):
            audio = seg.feed(np.full(FRAME, probability, np.float32), probability)
            if audio is not None:
                out.append(audio)
    return out


def test_segmenter_joins_short_gaps_and_keeps_the_start():
    out = feed(Segmenter(), [(0, 30), (0.9, 20), (0.1, 10), (0.9, 20), (0, 40)])
    assert len(out) == 1
    frames = len(out[0]) // FRAME
    assert 50 + 25 <= frames <= 50 + 25 + 10  # speech and gap, closing silence, a little lead-in


def test_segmenter_drops_clicks_and_splits_monologues():
    assert feed(Segmenter(), [(0, 10), (0.9, 3), (0, 40)]) == []
    assert len(feed(Segmenter(max_length=1.0), [(0.9, 100)])) == 3
