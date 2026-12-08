"""Audio and action representation shared by training, evaluation and the demo."""

from __future__ import annotations

import io
import subprocess
import wave

ACTIONS = {
    0: ("", "No marker"),
    1: ("stop", "Mark out"),
    2: ("go", "Mark in"),
    3: ("yes", "Keep take"),
    4: ("no", "Review take"),
}
LABELS = {word: action for action, (word, _) in ACTIONS.items() if word}
LABELS.update({"_unknown_": 0, "_silence_": 0})
PROMPT = (
    "Listen to the English audio. Choose the one digit for the spoken command: "
    "0 for any other sound, silence, or unclear speech; "
    "1 for stop; 2 for go; 3 for yes; 4 for no. Return only the digit."
)
RATE = 16_000


def normalize_audio(data: bytes) -> bytes:
    """Decode browser audio or a dataset WAV to mono, 16 kHz PCM."""
    with io.BytesIO(data) as buffer:
        try:
            with wave.open(buffer) as source:
                if (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (1, 2, RATE):
                    if 0 < source.getnframes() <= 5 * RATE:
                        if len(source.readframes(source.getnframes())) == source.getnframes() * 2:
                            return data
        except (EOFError, wave.Error):
            pass
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-t", "5",
         "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"],
        input=data, capture_output=True, timeout=10, check=False,
    )
    if result.returncode or not result.stdout:
        raise ValueError("Could not decode the audio")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        target.writeframes(result.stdout)
    return buffer.getvalue()
