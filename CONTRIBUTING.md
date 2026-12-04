# Contributing to Gestify

Thank you for considering a contribution to Gestify. This project is a Python desktop application for hand-gesture recognition, ASL fingerspelling experiments, custom gesture training, and offline English speech-to-text.

## Development environment

- Python 3.11
- A webcam for hand-recognition features
- A microphone for speech-to-text testing
- Windows or Linux

Follow the installation and model-download instructions in [README.md](README.md). Use a virtual environment and install the dependencies from `requirements.txt`.

## Run and check the application

From the project directory:

```bash
python app.py --check
python app.py
```

The check command reports the local runtime and dependency status. Run the application to manually verify any interface or recognition changes.

## Before opening a pull request

- Keep changes focused and explain the problem they solve.
- Test the affected feature on your available hardware.
- If a change affects camera processing, test with a visible hand and note any camera or lighting assumptions.
- If a change affects custom recognition, verify that existing saved samples remain compatible.
- If a change affects speech-to-text, verify microphone capture and local model loading.
- Update the README when user-facing behavior or setup instructions change.
- Do not commit virtual environments, cache directories, personal recordings, training data, or downloaded model binaries unless the change explicitly requires them.
- Do not claim recognition accuracy or performance improvements without measured results.

## Pull request description

Include:
1. What changed.
2. Why the change is needed.
3. How you tested it.
4. Any known limitations or screenshots relevant to the change.

Keep the project experimental limitations clear: Gestify is not a complete ASL sentence translator, and the current speech-to-text feature supports English.
