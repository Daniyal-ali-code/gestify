#!/usr/bin/env python3
"""Create a clean Gestify project folder from the current repository sources.

Usage:
    python sign_language_setup.py
    python sign_language_setup.py --dir MyGestify --no-run
    python sign_language_setup.py --no-venv --no-install
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_FILES = (
    "app.py",
    "speech_to_text.py",
    "settings.json",
    "requirements.txt",
    "run.bat",
    "run.sh",
    "README.md",
)
MEDIAPIPE_VERSION = "0.10.14"


def find_python_311():
    if sys.version_info[:2] == (3, 11):
        return [sys.executable]

    candidates = [["py", "-3.11"], ["python3.11"]] if os.name == "nt" else [
        ["python3.11"], ["python", "-3.11"]
    ]
    for candidate in candidates:
        try:
            result = subprocess.run(
                candidate + ["--version"],
                check=True,
                capture_output=True,
                text=True,
            )
            if "Python 3.11." in result.stdout + result.stderr:
                return candidate
        except (OSError, subprocess.CalledProcessError):
            continue
    raise RuntimeError(
        "Python 3.11 is required. Install Python 3.11 and run this setup again."
    )


def run(command, *, cwd):
    print("+", " ".join(str(part) for part in command))
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Set up a fresh Gestify project")
    parser.add_argument("--dir", default="SignLanguageAI", help="destination folder")
    parser.add_argument("--no-venv", action="store_true", help="use the current Python")
    parser.add_argument("--no-install", action="store_true", help="skip package installation")
    parser.add_argument("--no-run", action="store_true", help="do not launch Gestify")
    parser.add_argument(
        "--download-speech-model",
        action="store_true",
        help="download Whisper Base once for offline speech-to-text",
    )
    args = parser.parse_args()

    destination = Path(args.dir).expanduser()
    if not destination.is_absolute():
        destination = SOURCE_DIR / destination
    destination = destination.resolve()

    if destination == SOURCE_DIR:
        raise RuntimeError("Choose a destination folder, not the source repository itself.")

    destination.mkdir(parents=True, exist_ok=True)
    for filename in PROJECT_FILES:
        source = SOURCE_DIR / filename
        if source.is_file():
            shutil.copy2(source, destination / filename)

    if not (destination / "app.py").is_file():
        raise RuntimeError("app.py was not found beside sign_language_setup.py.")

    (destination / "models").mkdir(exist_ok=True)
    (destination / "data").mkdir(exist_ok=True)

    python_command = [sys.executable]
    if not args.no_venv:
        base_python = find_python_311()
        venv_path = destination / ".venv"
        run(base_python + ["-m", "venv", str(venv_path)], cwd=destination)
        python_command = [
            str(venv_path / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
        ]

    if not args.no_install:
        run(
            python_command + ["-m", "pip", "install", "--upgrade", "pip"],
            cwd=destination,
        )
        run(
            python_command + ["-m", "pip", "install", "-r", "requirements.txt"],
            cwd=destination,
        )
        run(
            python_command + [
                "-m", "pip", "install", "--no-deps",
                f"mediapipe=={MEDIAPIPE_VERSION}",
            ],
            cwd=destination,
        )

    if args.download_speech_model:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Install requirements first, then rerun with --download-speech-model."
            ) from exc
        print("Downloading Whisper Base for offline speech-to-text...")
        WhisperModel("base", device="cpu", compute_type="int8")
        print("Offline speech model is ready in the local model cache.")
    else:
        print("To prepare offline speech-to-text, rerun with --download-speech-model.")

    print(f"Gestify project created at: {destination}")
    print("The app downloads missing MediaPipe model files when first launched.")

    if not args.no_run:
        run(python_command + ["app.py"], cwd=destination)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Setup failed: {exc}")
