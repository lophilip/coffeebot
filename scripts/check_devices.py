"""Lists and tests the camera, microphone, speaker, GPU and Claude.

Takes one picture (saved as data/camera_test.jpg), records three seconds, and plays it back.
--list only lists devices. --claude also makes one tiny API call.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coffeebot.config import DATA, ConfigError, load_settings  # noqa: E402


def devices(kind: str) -> list[str]:
    out = subprocess.run(["pactl", "list", "short", kind], capture_output=True, text=True).stdout
    return [line.split("\t")[1] for line in out.splitlines() if "\t" in line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--claude", action="store_true")
    args = parser.parse_args()
    try:
        settings = load_settings()
    except ConfigError as e:
        sys.exit(f"Problem in a settings file:\n  {e}")

    import ctranslate2

    print("Cameras:    ", ", ".join(sorted(str(p) for p in Path("/dev").glob("video*"))) or "none")
    print("Microphones:", "\n             ".join(d for d in devices("sources") if not d.endswith(".monitor")) or "none")
    print("Speakers:   ", "\n             ".join(devices("sinks")) or "none")
    print("NVIDIA GPU: ", "yes" if ctranslate2.get_cuda_device_count() else "no, speech will use the CPU")

    if args.claude:
        import anthropic

        try:
            reply = anthropic.Anthropic(api_key=settings.api_key, base_url=settings.url, max_retries=0).messages.create(
                model=settings.vision_model, max_tokens=500, output_config={"effort": "low"},
                messages=[{"role": "user", "content": "Say hello in three words."}])
            print("Claude:     ", "".join(b.text for b in reply.content if b.type == "text"))
        except (anthropic.AnthropicError, TypeError) as e:
            print("Claude:      FAILED:", e)
    if args.list:
        return

    import cv2

    cap = cv2.VideoCapture(int(settings.camera) if settings.camera.isdigit() else settings.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
    frame = None
    for _ in range(15):  # let the exposure settle
        ok, picture = cap.read()
        frame = picture if ok else frame
    cap.release()
    if frame is None:
        print("Camera test:  FAILED, no picture")
    else:
        DATA.mkdir(exist_ok=True)
        cv2.imwrite(str(DATA / "camera_test.jpg"), frame)
        print(f"Camera test:  {frame.shape[1]}x{frame.shape[0]}, saved to {DATA / 'camera_test.jpg'}")

    print("Sound test:   say something for 3 seconds...")
    record = ["parec", "--format=s16le", "--rate=16000", "--channels=1"]
    play = ["pacat", "--playback", "--format=s16le", "--rate=16000", "--channels=1"]
    if settings.microphone:
        record.append(f"--device={settings.microphone}")
    if settings.speaker:
        play.append(f"--device={settings.speaker}")
    process = subprocess.Popen(record, stdout=subprocess.PIPE)
    audio = process.stdout.read(16000 * 2 * 3)
    process.terminate()
    print("              playing it back")
    subprocess.run(play, input=audio)


if __name__ == "__main__":
    main()
