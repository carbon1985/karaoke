#!/usr/bin/env python3
"""
MP3 Vocal Separation & Pitch-to-MIDI Converter
================================================
Pipeline:
  1. Demucs: Separate vocals and accompaniment
  2. PYIN:   Extract raw F0 from vocals
  3. Post-process: Clean, smooth, quantize F0 -> MIDI notes
  4. Output:  JSON + MIDI file + Summary

Dependencies:
  pip install demucs librosa numpy scipy mido soundfile torch

Usage:
  python mp3_to_midi.py input.mp3
  python mp3_to_midi.py input.mp3 -o ./output --confidence 0.3 --smooth-size 21
"""

import argparse
import os
import sys
import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import median_filter
from tools import (
    separate_vocals as tools_separate_vocals,
    extract_f0 as tools_extract_f0,
    post_process_f0_v2 as tools_post_process_f0_v2,
    post_process_f0 as tools_post_process_f0,
)
from pathlib import Path
import json
import time

try:
    import mido
    from mido import Message, MidiFile, MidiTrack, MetaMessage
    HAS_MIDO = True
except ImportError:
    HAS_MIDO = False


# ============================================================
# Step 1: Vocal Separation (Demucs)
# ============================================================


def separate_vocals(input_path, output_dir, model="htdemucs"):
    """
    Use Demucs to separate vocals and accompaniment.
    Supports: Demucs v4 (api), v3 (pretrained+apply), and CLI fallback.
    """
    import torch

    vocals_path = os.path.join(output_dir, "vocals.wav")
    accomp_path = os.path.join(output_dir, "accompaniment.wav")

    # -------------------------------------------------------
    # Strategy 1: Demucs v4+ (demucs.api)
    # -------------------------------------------------------
    try:
        import demucs.api
        print(f"  [Demucs v4] Using demucs.api with model: {model}")
        separator = demucs.api.Separator(model=model)
        origin, separated = separator.separate_audio_file(input_path)
        sr = separator.samplerate

        # Reuse preprocessing helpers from tools.py
        from tools import (
            separate_vocals, extract_f0, hz_to_midi_float, midi_to_note_name,
            correct_octave_jumps, smooth_vibrato, segment_notes, merge_short_gaps,
            post_process_f0, hysteresis_round, viterbi_pitch_quantize, enforce_min_dwell,
            merge_adjacent_close_notes, key_aware_quantize, detect_key, advanced_smooth,
            post_process_f0_v2
        )
    for note in notes_sorted:
        start_tick = int(note['start_time'] / seconds_per_tick)
        end_tick = int(note['end_time'] / seconds_per_tick)

        delta_start = max(0, start_tick - current_tick)

        track.append(Message(
            'note_on', note=note['midi_note'], velocity=64, time=delta_start
        ))

        delta_end = max(1, end_tick - start_tick)
        track.append(Message(
            'note_off', note=note['midi_note'], velocity=64, time=delta_end
        ))

        current_tick = end_tick

    mid.save(output_path)
    print(f"  MIDI file saved: {output_path}")


def save_json(notes, output_path, source_path, args):
    """Save notes as JSON with metadata."""
    output_data = {
        "source": source_path,
        "params": {
            "demucs_model": args.model,
            "f0_range_hz": [args.fmin, args.fmax],
            "confidence_threshold": args.confidence,
            "smooth_kernel_size": args.smooth_size,
            "min_note_duration_ms": args.min_duration,
            "merge_gap_ms": args.merge_gap,
        },
        "total_notes": len(notes),
        "notes": [
            {**note, "note_name": midi_to_note_name(note['midi_note'])}
            for note in notes
        ]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"  JSON saved: {output_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="MP3 Vocal Separation & Pitch-to-MIDI Converter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python mp3_to_midi.py song.mp3
  python mp3_to_midi.py song.mp3 -o ./output --confidence 0.3 --smooth-size 21
  python mp3_to_midi.py song.mp3 --fmin 80 --fmax 800 --min-duration 100
        """
    )
    parser.add_argument("input", help="Input MP3/WAV file path")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: same as input file)")
    parser.add_argument("--model", default="htdemucs",
                        choices=["htdemucs", "htdemucs_ft", "mdx", "mdx_extra"],
                        help="Demucs model name (default: htdemucs)")
    parser.add_argument("--fmin", type=float, default=65.0,
                        help="Minimum F0 frequency in Hz (default: 65, C2)")
    parser.add_argument("--fmax", type=float, default=1047.0,
                        help="Maximum F0 frequency in Hz (default: 1047, C6)")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="PYIN voiced confidence threshold 0-1 (default: 0.5)")
    parser.add_argument("--smooth-size", type=int, default=15,
                        help="Median filter kernel for vibrato smoothing, odd (default: 15)")
    parser.add_argument("--min-duration", type=float, default=80.0,
                        help="Minimum note duration in ms (default: 80)")
    parser.add_argument("--merge-gap", type=float, default=50.0,
                        help="Merge same-pitch notes with gap < N ms (default: 50)")
    parser.add_argument("--skip-separation", action="store_true",
                        help="Skip Demucs separation, use existing vocals.wav in output dir")
    parser.add_argument("--bpm", type=int, default=120,
                        help="BPM for MIDI file output (default: 120)")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.input))
    os.makedirs(output_dir, exist_ok=True)
    base_name = Path(args.input).stem

    total_start = time.time()

    # ----------------------------------------------------------
    # Step 1: Vocal Separation
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 1/4: Separating vocals with Demucs")
    print("=" * 60)

    if args.skip_separation:
        vocals_path = os.path.join(output_dir, "vocals.wav")
        if not os.path.exists(vocals_path):
            print(f"  Error: --skip-separation but {vocals_path} not found!")
            sys.exit(1)
        sr = None
        print(f"  Using existing vocals: {vocals_path}")
    else:
        # Use tools.separate_vocals implementation
        vocals_path, accomp_path, sr = tools_separate_vocals(
            args.input, output_dir, model=args.model
        )

    # ----------------------------------------------------------
    # Step 2: F0 Extraction
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 2/4: Extracting F0 (pitch) from vocals")
    print("=" * 60)

    f0, voiced_flags, voiced_probs, times, sr = tools_extract_f0(
        vocals_path, sr=sr, fmin=args.fmin, fmax=args.fmax
    )

    # ----------------------------------------------------------
    # Step 3: Post-Processing
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 3/4: Post-processing F0 -> MIDI notes")
    print("=" * 60)

    notes = tools_post_process_f0_v2(
        f0, voiced_probs, times,
        confidence_threshold=args.confidence,
        median_filter_size=args.smooth_size,
        min_note_duration_ms=args.min_duration,
        merge_gap_ms=args.merge_gap,
    )

    # ----------------------------------------------------------
    # Step 4: Output
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 4/4: Saving results")
    print("=" * 60)

    json_path = os.path.join(output_dir, f"{base_name}_midi_notes.json")
    save_json(notes, json_path, args.input, args)

    midi_path = os.path.join(output_dir, f"{base_name}.mid")
    save_midi_file(notes, midi_path, bpm=args.bpm)

    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    if notes:
        midi_notes_set = sorted(set(n['midi_note'] for n in notes))
        lowest = midi_to_note_name(midi_notes_set[0])
        highest = midi_to_note_name(midi_notes_set[-1])
        avg_duration = np.mean([n['duration'] for n in notes]) * 1000

        print(f"  Total notes:       {len(notes)}")
        print(f"  Pitch range:       {lowest} ({midi_notes_set[0]}) ~ {highest} ({midi_notes_set[-1]})")
        print(f"  Avg note duration: {avg_duration:.0f} ms")

        from collections import Counter
        pitch_counter = Counter(n['midi_note'] for n in notes)
        top_5 = pitch_counter.most_common(5)
        print(f"  Top 5 pitches:     {', '.join(f'{midi_to_note_name(p)}({c})' for p, c in top_5)}")

        print(f"\n  {'#':<5} {'Note':<6} {'MIDI':<6} {'Start(s)':<10} {'End(s)':<10} {'Dur(ms)':<8}")
        print("  " + "-" * 50)
        for i, note in enumerate(notes[:25]):
            name = midi_to_note_name(note['midi_note'])
            print(f"  {i:<5} {name:<6} {note['midi_note']:<6} "
                  f"{note['start_time']:<10.3f} {note['end_time']:<10.3f} {note['duration']*1000:<8.0f}")
        if len(notes) > 25:
            print(f"  ... and {len(notes) - 25} more notes")

    print(f"\n  Total time: {total_elapsed:.1f}s")
    print(f"  Output directory: {os.path.abspath(output_dir)}")
    print("\nDone!")


if __name__ == "__main__":
    main()
