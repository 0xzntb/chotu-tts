"""Synthesize a Hungarian sentence to a WAV file with the ONNX backend.

Uses Hungarian text-to-phoneme (lang="hu"). The v0.3 model and voices are
English-trained, so the voice sounds English-accented.

Run: python examples/hungarian.py
"""

import wave

import numpy as np

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

TEXT = "Helló világ! Ez egy magyar mondat."
OUT = "hungarian.wav"


def main() -> None:
    tts = OnnxBackend(
        model_path=get_onnx_model_path("int8_mm"),  # fp32 | int8_mm | int8_all
        vocab_path=get_vocab_path(),
    )
    voice_path = get_voice_path("af_heart")

    audio = tts.synthesize(TEXT, voice="af_heart", voice_path=voice_path, lang="hu")

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(OUT, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        wf.writeframes(pcm.tobytes())

    print(f"wrote {OUT} ({audio.size / tts.sample_rate:.2f}s @ {tts.sample_rate} Hz)")


if __name__ == "__main__":
    main()
