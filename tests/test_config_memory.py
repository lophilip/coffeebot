import re
from datetime import datetime

import pytest

from coffeebot.config import ROOT, VOICE_MODELS, ConfigError, load_personality, load_settings, voice_files
from coffeebot.memory import Memory


SAMPLE = ROOT / "settings.ini.sample"


def edited(tmp_path, file, old, new):
    text = (SAMPLE if file == "settings.ini" else ROOT / file).read_text()
    assert old in text
    path = tmp_path / file
    path.write_text(text.replace(old, new))
    return path


def test_defaults_match_what_was_agreed():
    p, s = load_personality(), load_settings(SAMPLE)
    assert (p.name, p.speed) == ("coffeebot", 0.9)
    assert p.face_excuse == "Eguana is on a budget and couldn't afford a better computer."
    assert "\n" not in p.description and "degrading task" in p.description
    assert not s.require_coffee_machine and s.keurig_region is None
    assert s.api_key is None  # the sample is committed


def test_linger_is_two_seconds_unless_set(tmp_path):
    assert load_settings(edited(tmp_path, "settings.ini", "linger_seconds =", "; linger_seconds =")).linger_seconds == 2


@pytest.mark.parametrize("value,expect", [("yes", True), ("no", False)])
def test_sighs_can_be_on_or_off(tmp_path, value, expect):
    path = tmp_path / "personality.ini"
    text, changed = re.subn(r"(?m)^sighs =.*$", f"sighs = {value}", (ROOT / "personality.ini").read_text())
    assert changed == 1  # whichever way the owner has it set
    path.write_text(text)
    assert load_personality(path).sighs is expect


@pytest.mark.parametrize("old,new,expect", [
    ("linger_seconds =", "linger_seconds = soon", "linger_seconds should be a number"),
    ("require_coffee_machine = no", "require_coffee_machine = maybe", "should be yes or no"),
    ("keurig_region =", "keurig_region = 0.5, 0.5, 0.9, 0.1", "inside the picture"),
    ("keurig_region =", "keurig_region = 1,2", "four numbers"),
    ("chat_effort = low", "chat_effort = heroic", "should be one of"),
    ("[camera]", "[camera", "can't be read"),
])
def test_bad_settings_name_the_problem(tmp_path, old, new, expect):
    with pytest.raises(ConfigError, match=expect):
        load_settings(edited(tmp_path, "settings.ini", old, new))


def test_voice_model_can_be_chosen_or_left_out(tmp_path):
    path = tmp_path / "personality.ini"

    def load(line):
        text, changed = re.subn(r"(?m)^kokoro_model =.*\n", line, (ROOT / "personality.ini").read_text())
        assert changed == 1  # whichever one the owner has chosen
        path.write_text(text)
        return load_personality(path).kokoro_model

    for choice in VOICE_MODELS:
        assert load(f"kokoro_model = {choice}\n") == choice
    assert load("") == "full"
    with pytest.raises(ConfigError, match="should be one of full, fp16, int8"):
        load("kokoro_model = tiny\n")


def test_splitting_is_off_unless_turned_on(tmp_path):
    path = tmp_path / "personality.ini"
    for line, expect in (("", False), ("split_long_sentences = no\n", False), ("split_long_sentences = false\n", False),
                         ("split_long_sentences = yes\n", True), ("split_long_sentences = true\n", True)):
        path.write_text(f"[personality]\ndescription = x\ngoal = y\n[memory]\nface_excuse = z\n[voice]\n{line}")
        assert load_personality(path).split_long_sentences is expect


def test_engine_and_voices(tmp_path):
    path = tmp_path / "personality.ini"
    base = "[personality]\ndescription = x\ngoal = y\n[memory]\nface_excuse = z\n[voice]\n"

    def load(lines=""):
        path.write_text(base + lines)
        return load_personality(path)

    p = load()
    assert (p.engine, p.kokoro_voice, p.piper_voice, p.espeak_voice) == (
        "kokoro", "am_onyx", "en_US-kusal-medium", "en-us")
    assert voice_files(p) == ["kokoro-v1.0.onnx", "voices-v1.0.bin"]
    assert voice_files(load("engine = piper\npiper_voice = en_US-arctic-medium-speaker15\n")) == [
        "piper-en_US-arctic-medium.onnx", "piper-en_US-arctic-medium.onnx.json"]
    assert voice_files(load("engine = espeak\n")) == []
    with pytest.raises(ConfigError, match="should be one of kokoro, piper, espeak"):
        load("engine = parrot\n")
    with pytest.raises(ConfigError, match="should look like en_US-kusal-medium"):
        load("piper_voice = kusal\n")


def test_url_and_api_key(tmp_path):
    s = load_settings(edited(tmp_path, "settings.ini", "[ai]", "[ai]"))
    assert s.url == "https://api.anthropic.com" and s.api_key is None
    path = edited(tmp_path, "settings.ini", "url = https://api.anthropic.com", "url = http://localhost:8080/v1/")
    path.write_text(path.read_text().replace("api_key =", "api_key = sk-test-1"))
    s = load_settings(path)
    assert (s.url, s.api_key) == ("http://localhost:8080/v1", "sk-test-1") and "sk-test-1" not in repr(s)
    assert load_settings(edited(tmp_path, "settings.ini", "url = https://api.anthropic.com", "url =")).url is None


@pytest.mark.parametrize("old,new,expect", [
    ("url = https://api.anthropic.com", "url = api.anthropic.com", "url should be a web address"),
    ("api_key =", 'api_key = "sk-secret"', "api_key should hold only the key"),
])
def test_bad_url_or_key(tmp_path, old, new, expect):
    with pytest.raises(ConfigError, match=expect) as e:
        load_settings(edited(tmp_path, "settings.ini", old, new))
    assert "sk-secret" not in str(e.value)


def test_special_characters_are_fine(tmp_path):
    path = edited(tmp_path, "personality.ini", "couldn't afford", "is 100% broke; couldn't # afford")
    assert "100% broke; couldn't # afford" in load_personality(path).face_excuse


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="missing"):
        load_personality(tmp_path / "personality.ini")


def test_missing_personality_says_what_to_copy(tmp_path):
    (tmp_path / "personality.ini.sample").touch()
    with pytest.raises(ConfigError, match="Copy personality.ini.sample to personality.ini"):
        load_personality(tmp_path / "personality.ini")


def test_missing_settings_are_made_from_the_sample(tmp_path):
    (tmp_path / "settings.ini.sample").write_text(SAMPLE.read_text())
    assert load_settings(tmp_path / "settings.ini") == load_settings(SAMPLE)
    assert (tmp_path / "settings.ini").read_text() == SAMPLE.read_text()


def test_memory_survives_restart_and_totals_reset_daily(tmp_path):
    now = [datetime(2026, 12, 21, 9, 30)]
    db = tmp_path / "sub" / "memory.db"
    m = Memory(db, clock=lambda: now[0])
    m.add_note("Dave promised to quit.", ["Dave"])
    m.add_note("Someone asked about black holes.", [])
    m.add("coffee"), m.add("coffee"), m.add("usd", 0.25)
    m.close()

    m = Memory(db, clock=lambda: now[0])
    assert m.recent_notes() == ["2026-12-21 09:30 [Dave] Dave promised to quit.",
                                "2026-12-21 09:30 [no name given] Someone asked about black holes."]
    assert m.recent_notes(1)[0].endswith("black holes.")
    assert (m.today("coffee"), m.today("usd"), m.today("prevented")) == (2, 0.25, 0)
    now[0] = datetime(2026, 12, 22, 9, 0)
    m.add("usd", 0.5)
    assert m.today("coffee") == 0 and m.total("usd") == 0.75 and m.total("prevented") == 0
    m.close()
