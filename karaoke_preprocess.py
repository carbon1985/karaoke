import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import librosa
import soundfile as sf
import numpy as np
from tools import hz_to_midi_float


def run_demucs(input_mp3: str, out_dir: Path, model: str = "htdemucs"):
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "demucs",
        "-d", "cpu",
        "-n", model,
        "--two-stems", "vocals",
        "-o", str(out_dir),
        input_mp3,
    ]

    print("Running Demucs...")
    subprocess.run(cmd, check=True)

    song_name = Path(input_mp3).stem
    demucs_dir = out_dir / model / song_name

    vocals_src = demucs_dir / "vocals.wav"
    acc_src = demucs_dir / "no_vocals.wav"

    vocals_dst = out_dir / "vocals.wav"
    acc_dst = out_dir / "accompaniment.wav"

    shutil.copy(vocals_src, vocals_dst)
    shutil.copy(acc_src, acc_dst)

    return vocals_dst, acc_dst


def hz_to_midi(f0):
    if f0 is None or np.isnan(f0) or f0 <= 0:
        return None
    return hz_to_midi_float(f0)


def extract_f0(vocals_wav: Path, out_json: Path):
    print("Loading vocals...")
    y, sr = librosa.load(vocals_wav, sr=44100, mono=True)

    frame_length = 2048
    hop_length = 512

    print("Extracting F0 with librosa.pyin...")
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    rms = librosa.feature.rms(
        y=y,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]

    frames = []
    for i in range(len(f0)):
        time_sec = librosa.frames_to_time(i, sr=sr, hop_length=hop_length)

        cur_f0 = None if f0[i] is None or np.isnan(f0[i]) else float(f0[i])
        midi = hz_to_midi(cur_f0)

        frames.append({
            "index": i,
            "timeMs": round(time_sec * 1000, 2),
            "f0": None if cur_f0 is None else round(cur_f0, 3),
            "midi": None if midi is None else round(midi, 3),
            "voiced": bool(voiced_flag[i]),
            "voicedProb": round(float(voiced_prob[i]), 4),
            "rms": round(float(rms[i]), 6) if i < len(rms) else 0.0,
        })

    result = {
        "sampleRate": sr,
        "frameLength": frame_length,
        "hopLength": hop_length,
        "hopMs": round(hop_length / sr * 1000, 3),
        "pitchRange": {
            "fmin": "C2",
            "fmax": "C6"
        },
        "frames": frames
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Saved reference json: {out_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="input mp3 file")
    parser.add_argument("--out", default="output", help="output directory")
    parser.add_argument("--model", default="htdemucs", help="demucs model name")
    args = parser.parse_args()

    input_mp3 = args.input
    out_dir = Path(args.out)

    vocals_wav, accompaniment_wav = run_demucs(
        input_mp3=input_mp3,
        out_dir=out_dir,
        model=args.model
    )

    print(f"Vocals: {vocals_wav}")
    print(f"Accompaniment: {accompaniment_wav}")

    extract_f0(
        vocals_wav=vocals_wav,
        out_json=out_dir / "reference.json"
    )


if __name__ == "__main__":
    main()