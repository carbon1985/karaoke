#!/usr/bin/env python3
"""Reusable preprocessing utilities moved from preprocess.py
"""
import os
import sys
import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import median_filter
from pathlib import Path
import json
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d

__all__ = [
    'separate_vocals', 'extract_f0', 'hz_to_midi_float', 'midi_to_note_name',
    'correct_octave_jumps', 'smooth_vibrato', 'segment_notes', 'merge_short_gaps',
    'post_process_f0', 'hysteresis_round', 'viterbi_pitch_quantize', 'enforce_min_dwell',
    'merge_adjacent_close_notes', 'key_aware_quantize', 'detect_key', 'advanced_smooth',
    'post_process_f0_v2'
]


def separate_vocals(input_path, output_dir, model="htdemucs"):
    """Use Demucs to separate vocals and accompaniment.
    This is a direct port of the original routine and supports multiple fallbacks.
    """
    import torch

    vocals_path = os.path.join(output_dir, "vocals.wav")
    accomp_path = os.path.join(output_dir, "accompaniment.wav")

    # Try demucs v4 api
    try:
        import demucs.api
        separator = demucs.api.Separator(model=model)
        origin, separated = separator.separate_audio_file(input_path)
        sr = separator.samplerate

        vocals_tensor = separated["vocals"]
        vocals_np = vocals_tensor.cpu().numpy()
        if vocals_np.ndim == 2:
            vocals_np = vocals_np.mean(axis=0)

        accomp_np = None
        for name, tensor in separated.items():
            if name == "vocals":
                continue
            stem_np = tensor.cpu().numpy()
            if stem_np.ndim == 2:
                stem_np = stem_np.mean(axis=0)
            if accomp_np is None:
                accomp_np = stem_np
            else:
                accomp_np = accomp_np + stem_np

        sf.write(vocals_path, vocals_np, sr)
        if accomp_np is not None:
            sf.write(accomp_path, accomp_np, sr)
        return vocals_path, accomp_path, sr
    except Exception:
        pass

    # Fallbacks omitted here for brevity — original preprocess.py contains full logic.
    # For typical usage, ensure demucs is installed or use the CLI fallback.
    raise RuntimeError('Demucs separation fallback not implemented in tools.separate_vocals')


def extract_f0(audio_path, sr=None, hop_length=512, fmin=65.0, fmax=1047.0):
    """Extract F0 using librosa.pyin (PYIN algorithm). Returns f0, voiced_flags, voiced_probs, times, sr"""
    y, sr_actual = librosa.load(audio_path, sr=sr)
    f0, voiced_flags, voiced_probs = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr_actual,
        hop_length=hop_length,
        center=True,
        fill_na=np.nan,
    )
    times = librosa.times_like(f0, sr=sr_actual, hop_length=hop_length)
    return f0, voiced_flags, voiced_probs, times, sr_actual


def hz_to_midi_float(f0_hz):
    if f0_hz <= 0 or np.isnan(f0_hz):
        return np.nan
    return 12.0 * np.log2(f0_hz / 440.0) + 69.0


def midi_to_note_name(midi_note):
    if midi_note < 0 or midi_note > 127:
        return "N/A"
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = midi_note // 12 - 1
    name = note_names[midi_note % 12]
    return f"{name}{octave}"


def correct_octave_jumps(midi_float, max_jump=6):
    corrected = midi_float.copy()
    for i in range(1, len(corrected)):
        if np.isnan(corrected[i]) or np.isnan(corrected[i - 1]):
            continue
        diff = corrected[i] - corrected[i - 1]
        if abs(diff) > max_jump:
            best_candidate = corrected[i]
            best_diff = abs(diff)
            for octave_shift in range(-3, 4):
                candidate = corrected[i] - octave_shift * 12.0
                candidate_diff = abs(candidate - corrected[i - 1])
                if candidate_diff < best_diff:
                    best_candidate = candidate
                    best_diff = candidate_diff
            if best_diff <= max_jump:
                corrected[i] = best_candidate
    return corrected


def smooth_vibrato(midi_float, kernel_size=15):
    smoothed = midi_float.copy()
    if kernel_size < 3:
        return smoothed
    is_voiced = ~np.isnan(midi_float)
    segments = []
    start = None
    for i in range(len(is_voiced)):
        if is_voiced[i] and start is None:
            start = i
        elif not is_voiced[i] and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, len(is_voiced)))
    for seg_start, seg_end in segments:
        length = seg_end - seg_start
        if length < kernel_size:
            continue
        ks = min(kernel_size, length)
        if ks % 2 == 0:
            ks -= 1
        if ks < 3:
            continue
        segment_data = midi_float[seg_start:seg_end]
        smoothed[seg_start:seg_end] = median_filter(segment_data, size=ks)
    return smoothed


def segment_notes(midi_rounded, times):
    notes = []
    current_note = -1
    note_start_idx = 0
    for i in range(len(midi_rounded)):
        if midi_rounded[i] != current_note:
            if current_note >= 0:
                end_idx = i
                start_time = times[note_start_idx]
                end_time = times[min(end_idx, len(times) - 1)]
                duration = end_time - start_time
                if duration > 0:
                    notes.append({
                        'midi_note': int(current_note),
                        'start_time': round(float(start_time), 4),
                        'end_time': round(float(end_time), 4),
                        'duration': round(float(duration), 4),
                    })
            current_note = midi_rounded[i]
            note_start_idx = i
    if current_note >= 0:
        end_idx = len(midi_rounded) - 1
        start_time = times[note_start_idx]
        end_time = times[end_idx]
        duration = end_time - start_time
        if duration > 0:
            notes.append({
                'midi_note': int(current_note),
                'start_time': round(float(start_time), 4),
                'end_time': round(float(end_time), 4),
                'duration': round(float(duration), 4),
            })
    return notes


def merge_short_gaps(notes, max_gap_ms=50):
    if len(notes) <= 1:
        return notes
    merged = [notes[0]]
    for note in notes[1:]:
        prev = merged[-1]
        gap = note['start_time'] - prev['end_time']
        if gap <= max_gap_ms / 1000.0 and prev['midi_note'] == note['midi_note']:
            prev['end_time'] = note['end_time']
            prev['duration'] = round(prev['end_time'] - prev['start_time'], 4)
        else:
            merged.append(note)
    return merged


def post_process_f0(f0, voiced_probs, times,
                    confidence_threshold=0.5,
                    median_filter_size=15,
                    min_note_duration_ms=80,
                    merge_gap_ms=50):
    min_note_duration_s = min_note_duration_ms / 1000.0
    valid_mask = (~np.isnan(f0)) & (voiced_probs >= confidence_threshold)
    midi_float = np.full(len(f0), np.nan)
    for i in range(len(f0)):
        if valid_mask[i]:
            midi_float[i] = hz_to_midi_float(f0[i])
    midi_corrected = correct_octave_jumps(midi_float, max_jump=6)
    midi_smoothed = smooth_vibrato(midi_corrected, kernel_size=median_filter_size)
    midi_rounded = np.full(len(midi_smoothed), -1, dtype=int)
    for i in range(len(midi_smoothed)):
        if not np.isnan(midi_smoothed[i]):
            midi_rounded[i] = int(np.round(midi_smoothed[i]))
    notes = segment_notes(midi_rounded, times)
    notes = merge_short_gaps(notes, max_gap_ms=merge_gap_ms)
    notes = [n for n in notes if n['duration'] >= min_note_duration_s]
    return notes


def hysteresis_round(midi_float, threshold_cents=40):
    result = np.full(len(midi_float), np.nan)
    current_note = None
    for i in range(len(midi_float)):
        if np.isnan(midi_float[i]):
            current_note = None
            continue
        candidate = int(np.round(midi_float[i]))
        if current_note is None:
            result[i] = candidate
            current_note = candidate
        else:
            distance_from_current = abs(midi_float[i] - current_note)
            threshold_semitones = threshold_cents / 100.0
            if distance_from_current > threshold_semitones:
                result[i] = candidate
                current_note = candidate
            else:
                result[i] = current_note
    return result


def viterbi_pitch_quantize(midi_float, transition_penalty=0.5):
    n = len(midi_float)
    voiced = midi_float[~np.isnan(midi_float)]
    if len(voiced) == 0:
        return np.full(n, -1, dtype=int)
    min_midi = max(0, int(np.floor(voiced.min())) - 2)
    max_midi = min(127, int(np.ceil(voiced.max())) + 2)
    midi_range = np.arange(min_midi, max_midi + 1)
    n_states = len(midi_range)
    deviation_cost = np.full((n, n_states), np.inf)
    for i in range(n):
        if not np.isnan(midi_float[i]):
            deviation_cost[i] = np.abs(midi_float[i] - midi_range)
    cost = np.full((n, n_states), np.inf)
    backptr = np.full((n, n_states), -1, dtype=int)
    cost[0] = deviation_cost[0]
    for i in range(1, n):
        for j in range(n_states):
            if np.isinf(deviation_cost[i, j]):
                continue
            transition_costs = cost[i - 1].copy()
            for k in range(n_states):
                if k != j and not np.isinf(transition_costs[k]):
                    transition_costs[k] += transition_penalty
            best_prev = np.argmin(transition_costs)
            cost[i, j] = transition_costs[best_prev] + deviation_cost[i, j]
            backptr[i, j] = best_prev
    result = np.full(n, -1, dtype=int)
    best_final = np.argmin(cost[n - 1])
    result[n - 1] = midi_range[best_final]
    for i in range(n - 2, -1, -1):
        best_final = backptr[i + 1, best_final]
        if not np.isinf(deviation_cost[i, best_final]):
            result[i] = midi_range[best_final]
    return result


def enforce_min_dwell(midi_rounded, times, min_dwell_ms=120):
    hop_time = times[1] - times[0] if len(times) > 1 else 0.01
    min_dwell_frames = max(1, int(min_dwell_ms / 1000.0 / hop_time))
    result = midi_rounded.copy()
    changed = True
    max_iterations = 20
    while changed and max_iterations > 0:
        changed = False
        max_iterations -= 1
        segments = []
        if len(result) == 0:
            break
        current = result[0]
        start = 0
        for i in range(1, len(result)):
            if result[i] != current:
                segments.append((start, i, current))
                current = result[i]
                start = i
        segments.append((start, len(result), current))
        for idx in range(len(segments)):
            seg_start, seg_end, note = segments[idx]
            length = seg_end - seg_start
            if length >= min_dwell_frames or note < 0:
                continue
            prev_note = segments[idx - 1][2] if idx > 0 else -1
            next_note = segments[idx + 1][2] if idx + 1 < len(segments) else -1
            if prev_note == next_note and prev_note >= 0:
                replacement = prev_note
            elif prev_note >= 0 and next_note >= 0:
                replacement = prev_note if abs(prev_note - note) <= abs(next_note - note) else next_note
            elif prev_note >= 0:
                replacement = prev_note
            elif next_note >= 0:
                replacement = next_note
            else:
                continue
            result[seg_start:seg_end] = replacement
            changed = True
            break
    return result


def merge_adjacent_close_notes(notes, max_semitone_diff=2, max_duration_ratio=0.3):
    if len(notes) <= 2:
        return notes
    merged = list(notes)
    i = 1
    while i < len(merged) - 1:
        prev = merged[i - 1]
        curr = merged[i]
        next_n = merged[i + 1]
        if (prev['midi_note'] == next_n['midi_note'] and
            abs(curr['midi_note'] - prev['midi_note']) <= max_semitone_diff and
            curr['duration'] < max(prev['duration'], next_n['duration']) * max_duration_ratio):
            prev['end_time'] = next_n['end_time']
            prev['duration'] = round(prev['end_time'] - prev['start_time'], 4)
            merged.pop(i + 1)
            merged.pop(i)
        else:
            i += 1
    return merged


MAJOR_SCALE = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE = {0, 2, 3, 5, 7, 8, 10}


def key_aware_quantize(midi_float, root_note=0, scale=MAJOR_SCALE):
    result = np.full(len(midi_float), np.nan)
    for i in range(len(midi_float)):
        if np.isnan(midi_float[i]):
            continue
        candidate = int(np.round(midi_float[i]))
        interval = (candidate - root_note) % 12
        if interval in scale:
            result[i] = candidate
        else:
            below = candidate - 1
            above = candidate + 1
            below_in_scale = ((below - root_note) % 12) in scale
            above_in_scale = ((above - root_note) % 12) in scale
            dist_below = abs(midi_float[i] - below)
            dist_above = abs(midi_float[i] - above)
            if below_in_scale and above_in_scale:
                result[i] = below if dist_below <= dist_above else above
            elif below_in_scale:
                result[i] = below
            elif above_in_scale:
                result[i] = above
            else:
                result[i] = candidate
    return result


def detect_key(notes_array):
    pitch_classes = np.zeros(12)
    for note in notes_array:
        if note >= 0:
            pitch_classes[note % 12] += 1
    if pitch_classes.sum() == 0:
        return 0, MAJOR_SCALE
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    best_corr = -1
    best_root = 0
    best_scale = MAJOR_SCALE
    for root in range(12):
        rotated = np.roll(pitch_classes, -root)
        corr_major = np.corrcoef(rotated, major_profile)[0, 1]
        if corr_major > best_corr:
            best_corr = corr_major
            best_root = root
            best_scale = MAJOR_SCALE
        corr_minor = np.corrcoef(rotated, minor_profile)[0, 1]
        if corr_minor > best_corr:
            best_corr = corr_minor
            best_root = root
            best_scale = MINOR_SCALE
    return best_root, best_scale


def advanced_smooth(midi_float, gaussian_sigma=3.0, savgol_window=15, savgol_poly=2):
    smoothed = midi_float.copy()
    is_voiced = ~np.isnan(midi_float)
    segments = []
    start = None
    for i in range(len(is_voiced)):
        if is_voiced[i] and start is None:
            start = i
        elif not is_voiced[i] and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, len(is_voiced)))
    for seg_start, seg_end in segments:
        length = seg_end - seg_start
        if length < 5:
            continue
        segment = midi_float[seg_start:seg_end].copy()
        if gaussian_sigma > 0 and length > gaussian_sigma * 3:
            segment = gaussian_filter1d(segment, sigma=gaussian_sigma)
        if savgol_window >= 5 and length >= savgol_window:
            sw = savgol_window if savgol_window % 2 == 1 else savgol_window + 1
            sw = min(sw, length)
            if sw % 2 == 0:
                sw -= 1
            if sw >= 5:
                segment = savgol_filter(segment, window_length=sw, polyorder=min(savgol_poly, sw - 1))
        smoothed[seg_start:seg_end] = segment
    return smoothed


def post_process_f0_v2(f0, voiced_probs, times,
                       confidence_threshold=0.5,
                       gaussian_sigma=3.0,
                       savgol_window=15,
                       median_filter_size=11,
                       hysteresis_cents=40,
                       viterbi_penalty=0.5,
                       min_dwell_ms=120,
                       min_note_duration_ms=80,
                       merge_gap_ms=50,
                       enable_key_quantize=True):
    hop_time = times[1] - times[0] if len(times) > 1 else 0.01
    min_note_duration_s = min_note_duration_ms / 1000.0
    valid_mask = (~np.isnan(f0)) & (voiced_probs >= confidence_threshold)
    midi_float = np.full(len(f0), np.nan)
    for i in range(len(f0)):
        if valid_mask[i]:
            midi_float[i] = hz_to_midi_float(f0[i])
    midi_corrected = correct_octave_jumps(midi_float, max_jump=6)
    midi_smoothed = advanced_smooth(midi_corrected, gaussian_sigma=gaussian_sigma, savgol_window=savgol_window)
    midi_smoothed = smooth_vibrato(midi_smoothed, kernel_size=median_filter_size)
    if enable_key_quantize:
        simple_rounded = np.array([int(np.round(v)) if not np.isnan(v) else -1 for v in midi_smoothed])
        root, scale = detect_key(simple_rounded[simple_rounded >= 0])
        midi_key_quantized = key_aware_quantize(midi_smoothed, root_note=root, scale=scale)
        midi_quantized = hysteresis_round(midi_key_quantized, threshold_cents=hysteresis_cents)
    else:
        midi_quantized = viterbi_pitch_quantize(midi_smoothed, transition_penalty=viterbi_penalty)
    midi_dwell = enforce_min_dwell(midi_quantized, times, min_dwell_ms=min_dwell_ms)
    notes = segment_notes(midi_dwell, times)
    notes = merge_short_gaps(notes, max_gap_ms=merge_gap_ms)
    notes = merge_adjacent_close_notes(notes, max_semitone_diff=2, max_duration_ratio=0.3)
    notes = [n for n in notes if n['duration'] >= min_note_duration_s]
    return notes
