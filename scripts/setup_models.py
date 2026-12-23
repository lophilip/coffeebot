"""Downloads the models into models/. Safe to run again: finished files are skipped."""
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffeebot.config import MODELS, load_settings  # noqa: E402

KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {
    "kokoro-v1.0.onnx": KOKORO + "kokoro-v1.0.onnx",
    "voices-v1.0.bin": KOKORO + "voices-v1.0.bin",
    "yolox_s.onnx": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
}


def main() -> None:
    import ctranslate2
    from faster_whisper import download_model

    MODELS.mkdir(exist_ok=True)
    for name, url in FILES.items():
        target = MODELS / name
        if target.exists():
            print(f"have  {name}")
            continue
        print(f"fetch {name}")
        partial = target.with_suffix(".partial")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(target)

    settings = load_settings()
    wanted = [settings.cpu_model]
    if settings.speech_device == "cuda" or ctranslate2.get_cuda_device_count():
        wanted.append(settings.gpu_model)
    for name in wanted:
        print(f"speech model {name}")
        download_model(name, output_dir=str(MODELS / f"whisper-{name}"))
    print("All models ready.")


if __name__ == "__main__":
    main()
