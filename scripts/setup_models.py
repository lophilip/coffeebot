"""Downloads the models into models/. Safe to run again: finished files are skipped."""
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffeebot.config import KOKORO_VOICES, MODELS, PIPER_VOICE, VOICE_MODELS, load_personality, load_settings, piper_file  # noqa: E402

KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
FILES = {
    "yolox_s.onnx": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
}


def voices(p) -> dict[str, str]:
    """The chosen Kokoro and Piper voices, whichever engine is in use, so that switching works straight away."""
    kokoro = VOICE_MODELS[p.kokoro_model]
    full, language, name, quality, _ = PIPER_VOICE.fullmatch(p.piper_voice).groups()
    piper, url = piper_file(p.piper_voice), f"{PIPER}{language[:2]}/{language}/{name}/{quality}/{full}.onnx"
    return {kokoro: KOKORO + kokoro, KOKORO_VOICES: KOKORO + KOKORO_VOICES, piper: url, f"{piper}.json": f"{url}.json"}


def main() -> None:
    import ctranslate2
    from faster_whisper import download_model

    MODELS.mkdir(exist_ok=True)
    settings = load_settings()
    for name, url in {**voices(load_personality()), **FILES}.items():
        target = MODELS / name
        if target.exists():
            print(f"have  {name}")
            continue
        print(f"fetch {name}")
        partial = target.with_suffix(".partial")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(target)

    wanted = [settings.cpu_model]
    if settings.speech_device == "cuda" or ctranslate2.get_cuda_device_count():
        wanted.append(settings.gpu_model)
    for name in wanted:
        print(f"speech model {name}")
        download_model(name, output_dir=str(MODELS / f"whisper-{name}"))
    print("All models ready.")


if __name__ == "__main__":
    main()
