# Coffeebot

A super-intelligent AI whose only job is telling people to drink less coffee. It hates the job.

It watches a Keurig through a webcam, makes one half-hearted remark to anyone who lingers, and chats by voice.
Say its name ("coffeebot") to talk to it at any time.

## Try it now, without API credits

```
cd ~/coffee_bot
coffee_env/bin/python -m coffeebot --text --demo
```

Type something and press Enter. It answers aloud with canned lines. Add `--mute` for captions only.

## Run it for real

1. Claim the API credits: on claude.ai, a Team Owner opens Organization settings > Billing and links a Console
   organization. This choice can't be changed without contacting support.
2. Create a key in that organization's Claude Console. In `settings.ini`, under `[ai]`, paste it after
   `api_key =`. `url` says where the models are; the default is Anthropic's. Another provider works if it accepts
   Anthropic's Messages API: set its `url`, `api_key` and model names. `settings.ini` is made from
   `settings.ini.sample` on first run and git ignores it, so the key stays on this computer. Don't put it in
   `settings.ini.sample`.
3. Test the devices: `coffee_env/bin/python scripts/check_devices.py --claude`
   (takes a picture, records three seconds and plays them back, and makes one tiny API call)
4. Start it: `coffee_env/bin/python -m coffeebot`

| Option | Effect |
|---|---|
| `--text` | Type instead of talking. No camera or microphone |
| `--no-camera` | Voice only |
| `--mute` | Captions only |
| `--demo` | Canned lines instead of Claude. Nothing is saved |

| Key | With `--text` | Effect |
|---|---|---|
| M | F2 | Mute: keeps going, captions only |
| P | F3 | Pause: stops watching and listening |
| R | F4 | Reload `personality.ini` |
| K | | Look for the Keurig again, after moving the camera |
| Q | Ctrl+Q | Quit |

## Settings

- **`personality.ini`**: name, character, goal, speech engine and voice, and the excuses for not remembering faces,
  not knowing more about how it was built, or sounding like a robot. Press R to apply. The comments list every engine
  and voice. Run `scripts/setup_models.py` after choosing a new Kokoro version or Piper voice.
- **`settings.ini`**: devices, timing, models and your key. Restart to apply. It's yours alone: git ignores it.
- **`settings.ini.sample`**: the shared copy that new `settings.ini` files start from.

Things you may want to change:

- **It accuses people getting water:** set `require_coffee_machine = yes`.
- **It can't find the Keurig:** set `keurig_region` by hand. `data/camera_test.jpg` shows what the camera sees.
- **Wrong microphone or speaker:** list them with `scripts/check_devices.py --list`, then fill in `[audio]`.
- **Better sighs:** put recordings (`.wav`) in a folder called `sighs`. Otherwise it generates a breathy noise.

## Setting it up on gaming2

Copy the folder without `coffee_env`, or use `git clone` and fill in the `settings.ini` made on first run. Then:

```
sudo apt install pulseaudio-utils    # parec and pacat, for recording and playing sound; also needed with PipeWire
python3 -m venv coffee_env
coffee_env/bin/pip install -r requirements-gpu.txt
coffee_env/bin/python scripts/setup_models.py
coffee_env/bin/python scripts/check_devices.py --list
```

The last command should say `NVIDIA GPU: yes`. If the GPU doesn't work, the log says so and speech recognition uses
the CPU instead. Run it inside `tmux` to see the same screen over SSH.

Put the camera to the side of the Keurig, 1 to 3 meters away, and the speakerphone within a meter of where people stand.

## What leaves the computer, and what is kept

- **Sent to Claude:** conversation text, pictures of the area around the Keurig and of the whole room while someone is
  at the Keurig, and one full picture when looking for the Keurig (up to three tries). The whole room can include
  bystanders and screens. Claude is told not to describe those, but they are in the picture.
- **Never sent or saved:** audio, and anything overheard outside a conversation.
- **Saved in `data/memory.db`:** short notes on conversations, names people gave, daily counts and spend. Delete the
  file to make it forget.
- **Saved in `data/coffeebot.log`:** the on-screen log: events and errors, never what people said. Look here if it
  misbehaved overnight. It's capped at about 3 MB. If replies are slow, `grep timing: data/coffeebot.log` shows how
  long each step took.

Put up a note saying it listens and keeps notes on conversations.

## Asking how it was built

It can answer a programmer's questions about its technology, files, hearing and vision. What it knows is in
`coffeebot/about.py`: update that when the code changes. Model names and timings come from `settings.ini`.

## Tests

```
coffee_env/bin/pip install -r requirements-dev.txt
coffee_env/bin/pytest -m "not models"   # seconds
coffee_env/bin/pytest -m models         # minutes: every downloaded speech model in turn, plays nothing
```

Speech models that aren't downloaded are skipped. To test just one, add for example `-k tiny.en`.

`tests/test_scenarios.py` plays out whole visits and programmer questions offline, with a pretend Claude. It can't judge
how good Claude's real answers are.
