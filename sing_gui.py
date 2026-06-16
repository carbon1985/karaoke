#!/usr/bin/env python3
"""
PySide6 karaoke singing UI inspired by Quanmin K Song.

Example:
  python sing_gui.py \
    --accompaniment output2/accompaniment.wav \
    --notes output2/midi_notes.json \
    --lyrics output2/不来也不去-陈奕迅.lrc

Optional:
  python sing_gui.py ... --simulate-pitch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QFontDatabase, QLinearGradient, QPainter, QPainterPath, QPen
    from PySide6.QtWidgets import (
        QApplication,
        QFileDialog,
        QComboBox,
        QHBoxLayout,
        QLabel,
        QMessageBox,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    PYSIDE6_IMPORT_ERROR: Optional[ImportError] = exc
else:
    PYSIDE6_IMPORT_ERROR = None


WINDOW_SECONDS = 5.0
CURSOR_RATIO = 0.34
PITCH_TOLERANCE_GREAT = 0.55
PITCH_TOLERANCE_GOOD = 1.1
FPS_MS = 33
CHINESE_FONT = "Noto Sans CJK SC"


@dataclass
class Note:
    midi: int
    start: float
    end: float
    duration: float
    name: str = ""
    result: str = "pending"
    samples: list[float] = field(default_factory=list)
    sample_times: list[float] = field(default_factory=list)
    rms_samples: list[float] = field(default_factory=list)
    judged: bool = False


@dataclass
class LyricLine:
    time: float
    text: str


@dataclass
class VocalSample:
    time: float
    midi: Optional[float]
    rms: float
    confidence: float


@dataclass
class ScoreState:
    pitch: float = 0.0
    emotion: float = 0.0
    technique: float = 0.0
    breath: float = 0.0
    rhythm: float = 0.0
    overall: float = 0.0


class AudioPlayer:
    def __init__(self, path: Path):
        self.path = path
        self.proc: Optional[subprocess.Popen] = None
        self.available = bool(shutil.which("ffplay"))

    def play(self, start_at: float = 0.0, path: Optional[Path] = None) -> None:
        self.stop()
        if not self.available:
            return
        if path is not None:
            self.path = path
        cmd = [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-ss",
            f"{max(0.0, start_at):.3f}",
            str(self.path),
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def pause(self) -> None:
        if self.proc and self.proc.poll() is None and os.name == "posix":
            os.kill(self.proc.pid, signal.SIGSTOP)

    def resume(self) -> None:
        if self.proc and self.proc.poll() is None and os.name == "posix":
            os.kill(self.proc.pid, signal.SIGCONT)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=0.8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class VocalRecorder:
    def __init__(self):
        self.path: Optional[Path] = None
        self.wave_file: Optional[wave.Wave_write] = None
        self.samplerate = 44100
        self.lock = threading.Lock()
        self.frames_written = 0

    def start(self) -> Path:
        self.stop()
        out_dir = Path("output_recordings")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"vocal-{datetime.now().strftime('%Y%m%d-%H%M%S')}.wav"
        self.wave_file = wave.open(str(self.path), "wb")
        self.wave_file.setnchannels(1)
        self.wave_file.setsampwidth(2)
        self.wave_file.setframerate(self.samplerate)
        self.frames_written = 0
        return self.path

    def write(self, samples: np.ndarray, samplerate: int) -> None:
        with self.lock:
            if not self.wave_file:
                return
            if samplerate != self.samplerate:
                samples = resample_audio(samples, samplerate, self.samplerate)
            samples = np.asarray(samples, dtype=np.float64)
            pcm = np.clip(samples, -1.0, 1.0)
            pcm16 = (pcm * 32767.0).astype(np.int16)
            self.wave_file.writeframes(pcm16.tobytes())
            self.frames_written += len(pcm16)

    def stop(self) -> Optional[Path]:
        with self.lock:
            if self.wave_file:
                self.wave_file.close()
            self.wave_file = None
            if self.path and self.frames_written > 0:
                return self.path
            return None


class PitchTracker:
    """Microphone pitch tracker using sounddevice, with an ALSA arecord fallback."""

    def __init__(self, min_midi: int, max_midi: int):
        self.min_midi = min_midi
        self.max_midi = max_midi
        self.current_midi: Optional[float] = None
        self.current_rms = 0.0
        self.current_confidence = 0.0
        self.enabled = False
        self.stream = None
        self.proc: Optional[subprocess.Popen] = None
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.sample_sink = None
        try:
            import sounddevice as sd  # type: ignore

            self.sd = sd
        except Exception:
            self.sd = None

    def start(self) -> bool:
        if self.stream or self.proc:
            return True
        if self.sd:
            return self._start_sounddevice()
        if shutil.which("arecord"):
            return self._start_arecord()
        return False

    def _start_sounddevice(self) -> bool:
        samplerate = 44100
        blocksize = 2048
        try:
            self.stream = self.sd.InputStream(
                channels=1,
                samplerate=samplerate,
                blocksize=blocksize,
                callback=lambda indata, frames, t, status: self._handle_audio_block(indata[:, 0], samplerate),
            )
            self.stream.start()
        except Exception:
            self.stream = None
            return False
        self.enabled = True
        return True

    def _start_arecord(self) -> bool:
        samplerate = 44100
        blocksize = 2048
        cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(samplerate), "-c", "1", "-t", "raw"]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except Exception:
            self.proc = None
            return False
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._read_arecord, args=(samplerate, blocksize), daemon=True)
        self.thread.start()
        self.enabled = True
        return True

    def stop(self) -> None:
        self.stop_event.set()
        if self.stream:
            self.stream.stop()
            self.stream.close()
        self.stream = None
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.enabled = False
        self.current_midi = None
        self.current_rms = 0.0
        self.current_confidence = 0.0

    def _read_arecord(self, samplerate: int, blocksize: int) -> None:
        if not self.proc or not self.proc.stdout:
            return
        bytes_per_block = blocksize * 2
        while not self.stop_event.is_set():
            data = self.proc.stdout.read(bytes_per_block)
            if len(data) < bytes_per_block:
                self.current_midi = None
                break
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float64) / 32768.0
            self._handle_audio_block(samples, samplerate)

    def set_sample_sink(self, sink) -> None:
        self.sample_sink = sink

    def _handle_audio_block(self, samples: np.ndarray, samplerate: int) -> None:
        if self.sample_sink:
            self.sample_sink(samples, samplerate)
        self._set_pitch(samples, samplerate)

    def _set_pitch(self, samples: np.ndarray, samplerate: int) -> None:
        samples = samples.astype(np.float64)
        rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
        self.current_rms = rms
        if rms < 0.012:
            self.current_midi = None
            self.current_confidence = 0.0
            return
        samples = samples - np.mean(samples)
        corr = np.correlate(samples, samples, mode="full")[len(samples) - 1 :]
        if corr[0] <= 1e-9:
            self.current_midi = None
            self.current_confidence = 0.0
            return
        low_hz = midi_to_hz(self.min_midi - 3)
        high_hz = midi_to_hz(self.max_midi + 3)
        min_lag = max(1, int(samplerate / high_hz))
        max_lag = min(len(corr) - 1, int(samplerate / low_hz))
        if max_lag <= min_lag:
            self.current_midi = None
            self.current_confidence = 0.0
            return
        segment = corr[min_lag:max_lag]
        lag = min_lag + int(np.argmax(segment))
        peak = float(corr[lag] / corr[0])
        if peak < 0.22:
            self.current_midi = None
            self.current_confidence = peak
            return
        hz = samplerate / lag
        self.current_midi = 69.0 + 12.0 * math.log2(hz / 440.0)
        self.current_confidence = peak


if PYSIDE6_IMPORT_ERROR is None:

    class PitchCanvas(QWidget):
        def __init__(self, app: "KaraokeWindow"):
            super().__init__()
            self.app = app
            self.setMinimumHeight(360)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        def paintEvent(self, event) -> None:  # noqa: N802
            p = QPainter(self)
            p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
            w = self.width()
            h = self.height()
            left_pad, right_pad, top_pad, bottom_pad = 48, 20, 26, 34
            plot_w = max(1, w - left_pad - right_pad)
            plot_h = max(1, h - top_pad - bottom_pad)
            cursor_x = left_pad + plot_w * CURSOR_RATIO
            visible_start = self.app.current_time - WINDOW_SECONDS * CURSOR_RATIO
            px_per_sec = plot_w / WINDOW_SECONDS

            bg = QLinearGradient(0, 0, 0, h)
            bg.setColorAt(0, QColor("#08141d"))
            bg.setColorAt(1, QColor("#0c1d28"))
            p.fillRect(self.rect(), bg)

            p.setPen(QPen(QColor("#123141"), 1))
            for i in range(6):
                x = left_pad + i * plot_w / 5
                p.drawLine(QPointF(x, top_pad), QPointF(x, top_pad + plot_h))
            for midi in range(self.app.min_midi, self.app.max_midi + 1):
                y = self.app.midi_to_y(midi, top_pad, plot_h)
                p.setPen(QPen(QColor("#214253" if midi % 12 == 0 else "#173040"), 1))
                p.drawLine(QPointF(left_pad, y), QPointF(w - right_pad, y))
                if midi in {self.app.min_midi, self.app.max_midi} or midi % 12 == 0:
                    p.setPen(QColor("#66808d"))
                    p.setFont(self.app.font(9))
                    p.drawText(QRectF(8, y - 9, 34, 18), Qt.AlignLeft | Qt.AlignVCenter, str(midi))

            for note in self.app.notes:
                if note.end < visible_start or note.start > visible_start + WINDOW_SECONDS:
                    continue
                x1 = left_pad + (note.start - visible_start) * px_per_sec
                x2 = left_pad + (note.end - visible_start) * px_per_sec
                y = self.app.midi_to_y(note.midi, top_pad, plot_h)
                fill, outline = self.app.note_colors(note)
                rect = QRectF(x1, y - 8, max(6.0, x2 - x1), 16)
                p.setPen(QPen(outline, 2))
                p.setBrush(fill)
                p.drawRoundedRect(rect, 7, 7)

            p.setPen(Qt.NoPen)
            p.setBrush(QColor(17, 240, 210, 35))
            p.drawRoundedRect(QRectF(cursor_x - 3, top_pad, 6, plot_h), 3, 3)
            p.setPen(QPen(QColor("#12efd2"), 2))
            p.drawLine(QPointF(cursor_x, top_pad), QPointF(cursor_x, top_pad + plot_h))

            sung = self.app.current_sung_midi() if self.app.running and not self.app.paused else None
            if sung is not None and self.app.min_midi - 2 <= sung <= self.app.max_midi + 2:
                y = self.app.midi_to_y(sung, top_pad, plot_h)
                path = QPainterPath()
                path.moveTo(cursor_x, y - 14)
                path.lineTo(cursor_x + 14, y)
                path.lineTo(cursor_x, y + 14)
                path.lineTo(cursor_x - 14, y)
                path.closeSubpath()
                p.setBrush(QColor("#f7cc57"))
                p.setPen(QPen(QColor("#fff6b8"), 2))
                p.drawPath(path)
            else:
                p.setPen(QColor("#55717d"))
                p.setFont(self.app.font(11))
                p.drawText(QRectF(cursor_x + 14, top_pad + plot_h - 26, 80, 24), Qt.AlignLeft, "静音")

            p.setPen(QColor("#9db0be"))
            p.setFont(self.app.font(11))
            p.drawText(QRectF(left_pad, h - 26, 220, 22), Qt.AlignLeft | Qt.AlignVCenter, f"{format_time(self.app.current_time)}   5秒视野")


    class LyricsCanvas(QWidget):
        def __init__(self, app: "KaraokeWindow"):
            super().__init__()
            self.app = app
            self.setFixedHeight(190)

        def paintEvent(self, event) -> None:  # noqa: N802
            p = QPainter(self)
            p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
            p.fillRect(self.rect(), QColor("#071018"))
            if not self.app.lyrics:
                return
            w = self.width()
            h = self.height()
            idx = current_lyric_index(self.app.lyrics, self.app.current_time)
            slots = [
                (idx - 1, h * 0.18, QColor("#5a707e"), 16, False),
                (idx, h * 0.48, QColor("#eef8ff"), 29, True),
                (idx + 1, h * 0.77, QColor("#718795"), 17, False),
            ]
            for line_idx, y, color, size, active in slots:
                if not 0 <= line_idx < len(self.app.lyrics):
                    continue
                text = self.app.lyrics[line_idx].text
                if active:
                    next_time = self.app.lyrics[line_idx + 1].time if line_idx + 1 < len(self.app.lyrics) else self.app.lyrics[line_idx].time + 5
                    progress = clamp((self.app.current_time - self.app.lyrics[line_idx].time) / max(0.3, next_time - self.app.lyrics[line_idx].time), 0, 1)
                    draw_progress_text(p, QRectF(0, y - 28, w, 56), text, progress, self.app.font(size, bold=True))
                else:
                    p.setPen(color)
                    p.setFont(self.app.font(size))
                    p.drawText(QRectF(0, y - 18, w, 36), Qt.AlignCenter, text)


    class ScorePanel(QWidget):
        def __init__(self, app: "KaraokeWindow"):
            super().__init__()
            self.app = app
            self.setFixedHeight(118)

        def paintEvent(self, event) -> None:  # noqa: N802
            p = QPainter(self)
            p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
            p.fillRect(self.rect(), QColor("#071018"))
            w = self.width()
            h = self.height()
            state = self.app.scores
            items = [
                ("音准", state.pitch, QColor("#12dc8b")),
                ("情感", state.emotion, QColor("#f06bd8")),
                ("技巧", state.technique, QColor("#8aa8ff")),
                ("气息", state.breath, QColor("#11d6d0")),
                ("节奏", state.rhythm, QColor("#f7cc57")),
            ]

            p.setPen(QColor("#edf8ff"))
            p.setFont(self.app.font(13, bold=True))
            p.drawText(QRectF(0, 6, 130, 30), Qt.AlignLeft | Qt.AlignVCenter, "实时评分")

            overall_rect = QRectF(w - 148, 12, 132, 86)
            p.setBrush(QColor("#101f2b"))
            p.setPen(QPen(QColor("#284657"), 1))
            p.drawRoundedRect(overall_rect, 6, 6)
            p.setPen(QColor("#f7cc57"))
            p.setFont(self.app.font(30, bold=True))
            p.drawText(overall_rect.adjusted(0, 4, 0, -24), Qt.AlignCenter, f"{state.overall:.0f}")
            p.setPen(QColor("#9db0be"))
            p.setFont(self.app.font(11))
            p.drawText(overall_rect.adjusted(0, 56, 0, 0), Qt.AlignCenter, "综合")

            left = 0
            right = max(left + 100, w - 172)
            bar_w = max(92, (right - left - 48) / len(items))
            y = 48
            for i, (name, value, color) in enumerate(items):
                x = left + i * bar_w
                p.setPen(QColor("#9db0be"))
                p.setFont(self.app.font(11))
                p.drawText(QRectF(x, y - 28, bar_w - 12, 22), Qt.AlignLeft | Qt.AlignVCenter, f"{name} {value:.0f}")
                bg = QRectF(x, y, bar_w - 18, 12)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#142735"))
                p.drawRoundedRect(bg, 6, 6)
                fg = QRectF(bg.x(), bg.y(), bg.width() * clamp(value / 100.0, 0, 1), bg.height())
                p.setBrush(color)
                p.drawRoundedRect(fg, 6, 6)
                p.setBrush(QColor(255, 255, 255, 25))
                p.drawRoundedRect(QRectF(fg.x(), fg.y(), fg.width(), max(1.0, fg.height() / 2)), 6, 6)


    class KaraokeWindow(QWidget):
        def __init__(self, accompaniment: Path, notes_path: Path, lyrics_path: Path, simulate: bool):
            super().__init__()
            self.accompaniment = accompaniment
            self.notes = load_notes(notes_path)
            self.lyrics = load_lrc(lyrics_path)
            self.min_midi = min(n.midi for n in self.notes) - 1
            self.max_midi = max(n.midi for n in self.notes) + 1
            self.simulate = simulate

            self.player = AudioPlayer(accompaniment)
            self.pitch = PitchTracker(self.min_midi, self.max_midi)
            self.recorder = VocalRecorder()
            self.running = False
            self.paused = False
            self.replay_mode = False
            self.started_at = 0.0
            self.elapsed_before_pause = 0.0
            self.current_time = 0.0
            self.score_total = 0
            self.scores = ScoreState()
            self.recent_samples: deque[VocalSample] = deque(maxlen=240)
            self.vocal_record_path: Optional[Path] = None
            self.replay_mix_path: Optional[Path] = None
            self.replay_started_at = 0.0
            self.replay_elapsed_before_pause = 0.0
            self.current_effect = "无"

            self.setWindowTitle("全民K歌风格演唱练习")
            self.resize(1080, 760)
            self.setMinimumSize(840, 620)
            self.setStyleSheet(APP_STYLE)

            self.title_label = QLabel(self.lyrics[0].text if self.lyrics else accompaniment.stem)
            self.title_label.setObjectName("titleLabel")
            self.status_label = QLabel("准备就绪")
            self.status_label.setObjectName("statusLabel")

            header = QHBoxLayout()
            header.addWidget(self.title_label, 1)
            header.addWidget(self.status_label, 0, Qt.AlignRight)

            self.pitch_canvas = PitchCanvas(self)
            self.score_panel = ScorePanel(self)
            self.lyrics_canvas = LyricsCanvas(self)

            self.start_btn = make_button("开始演唱", "primary")
            self.pause_btn = make_button("暂停", "secondary")
            self.restart_btn = make_button("重新开始", "secondary")
            self.stop_btn = make_button("结束演唱", "danger")
            self.start_btn.clicked.connect(self.start)
            self.pause_btn.clicked.connect(self.toggle_pause)
            self.restart_btn.clicked.connect(self.restart)
            self.stop_btn.clicked.connect(self.stop)

            self.replay_pause_btn = make_button("暂停", "secondary")
            self.save_btn = make_button("保存", "primary")
            self.resing_btn = make_button("重新演唱", "secondary")
            self.tune_btn = make_button("AI修音", "secondary")
            self.effect_combo = QComboBox()
            self.effect_combo.addItems(["无", "KTV", "录音棚", "演唱会", "大厅", "空灵"])
            self.effect_combo.currentTextChanged.connect(self.change_effect)
            self.replay_pause_btn.clicked.connect(self.toggle_replay_pause)
            self.save_btn.clicked.connect(self.save_mix)
            self.resing_btn.clicked.connect(self.restart)
            self.tune_btn.clicked.connect(self.ai_tune)

            self.score_label = QLabel("综合 0 | Perfect 0")
            self.score_label.setObjectName("scoreLabel")

            controls = QHBoxLayout()
            controls.setSpacing(14)
            controls.addWidget(self.start_btn)
            controls.addWidget(self.pause_btn)
            controls.addWidget(self.restart_btn)
            controls.addWidget(self.stop_btn)
            controls.addWidget(self.replay_pause_btn)
            controls.addWidget(self.save_btn)
            controls.addWidget(self.resing_btn)
            controls.addWidget(self.tune_btn)
            controls.addWidget(self.effect_combo)
            controls.addStretch(1)
            controls.addWidget(self.score_label)

            layout = QVBoxLayout(self)
            layout.setContentsMargins(24, 16, 24, 18)
            layout.setSpacing(12)
            layout.addLayout(header)
            layout.addWidget(self.pitch_canvas, 1)
            layout.addWidget(self.score_panel, 0)
            layout.addWidget(self.lyrics_canvas, 0)
            layout.addLayout(controls)

            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(FPS_MS)
            self.set_replay_controls(False)

        def closeEvent(self, event) -> None:  # noqa: N802
            self.player.stop()
            self.pitch.stop()
            self.recorder.stop()
            event.accept()

        def font(self, size: int, bold: bool = False) -> QFont:
            font = QFont(CHINESE_FONT, size)
            font.setBold(bold)
            return font

        def start(self) -> None:
            if self.replay_mode:
                self.exit_replay_mode()
            if self.running and self.paused:
                self.toggle_pause()
                return
            if self.running:
                return
            self.running = True
            self.paused = False
            self.started_at = time.perf_counter()
            self.elapsed_before_pause = 0.0
            self.player.play(0.0)
            self.vocal_record_path = self.recorder.start()
            self.pitch.set_sample_sink(self.record_audio_block)
            mic_ok = self.pitch.start()
            if not self.player.available:
                self.status_label.setText("缺少 ffplay，仅显示时间轴")
            elif mic_ok:
                self.status_label.setText("演唱中：麦克风音准检测已开启")
            elif self.simulate:
                self.status_label.setText("演唱中：模拟音高预览")
            else:
                self.status_label.setText("演唱中：未检测到可用录音输入")

        def toggle_pause(self) -> None:
            if not self.running:
                return
            if not self.paused:
                self.paused = True
                self.elapsed_before_pause = self.current_time
                self.player.pause()
                self.pause_btn.setText("继续")
                self.status_label.setText("已暂停")
            else:
                self.paused = False
                self.started_at = time.perf_counter() - self.elapsed_before_pause
                self.player.resume()
                self.pause_btn.setText("暂停")
                self.status_label.setText("演唱中")

        def restart(self) -> None:
            self.stop(reset_time=True, enter_replay=False)
            for note in self.notes:
                note.result = "pending"
                note.samples.clear()
                note.sample_times.clear()
                note.rms_samples.clear()
                note.judged = False
            self.score_total = 0
            self.scores = ScoreState()
            self.recent_samples.clear()
            self.score_label.setText("综合 0 | Perfect 0")
            self.start()

        def stop(self, reset_time: bool = False, enter_replay: bool = True) -> None:
            self.player.stop()
            self.pitch.stop()
            self.pitch.set_sample_sink(None)
            recorded = self.recorder.stop()
            if recorded:
                self.vocal_record_path = recorded
            self.running = False
            self.paused = False
            self.pause_btn.setText("暂停")
            if reset_time:
                self.current_time = 0.0
            if enter_replay and not reset_time:
                self.enter_replay_mode()
            else:
                self.status_label.setText("已结束")
            self.update_canvases()

        def set_replay_controls(self, replay: bool) -> None:
            for widget in [self.start_btn, self.pause_btn, self.restart_btn, self.stop_btn]:
                widget.setVisible(not replay)
            for widget in [self.replay_pause_btn, self.save_btn, self.resing_btn, self.tune_btn, self.effect_combo]:
                widget.setVisible(replay)

        def enter_replay_mode(self) -> None:
            self.replay_mode = True
            self.set_replay_controls(True)
            self.current_time = 0.0
            self.replay_elapsed_before_pause = 0.0
            self.replay_pause_btn.setText("暂停")
            if not self.vocal_record_path or not self.vocal_record_path.exists():
                self.status_label.setText("回放模式：未录到人声，仅可保存伴奏混音")
            else:
                self.status_label.setText("回放模式：正在播放录音与伴奏")
            self.build_replay_mix()
            if self.replay_mix_path:
                self.player.play(0.0, self.replay_mix_path)
                self.replay_started_at = time.perf_counter()

        def exit_replay_mode(self) -> None:
            self.player.stop()
            self.replay_mode = False
            self.set_replay_controls(False)
            self.replay_pause_btn.setText("暂停")
            self.current_time = 0.0
            self.status_label.setText("准备就绪")

        def toggle_replay_pause(self) -> None:
            if not self.replay_mode:
                return
            if not self.paused:
                self.paused = True
                self.replay_elapsed_before_pause = self.current_time
                self.player.pause()
                self.replay_pause_btn.setText("继续")
                self.status_label.setText("回放已暂停")
            else:
                self.paused = False
                self.replay_started_at = time.perf_counter() - self.replay_elapsed_before_pause
                self.player.resume()
                self.replay_pause_btn.setText("暂停")
                self.status_label.setText("回放中")

        def tick(self) -> None:
            if self.running and not self.paused:
                self.current_time = max(0.0, time.perf_counter() - self.started_at)
                self.collect_pitch()
                self.judge_notes()
                self.update_scores()
            elif self.replay_mode and not self.paused:
                self.current_time = max(0.0, time.perf_counter() - self.replay_started_at)
            self.update_canvases()

        def update_canvases(self) -> None:
            self.pitch_canvas.update()
            self.score_panel.update()
            self.lyrics_canvas.update()

        def record_audio_block(self, samples: np.ndarray, samplerate: int) -> None:
            if self.running and not self.paused:
                self.recorder.write(samples, samplerate)

        def collect_pitch(self) -> None:
            sample = self.current_vocal_sample()
            self.recent_samples.append(sample)
            if sample.midi is None:
                return
            for note in self.notes:
                if note.start <= self.current_time <= note.end:
                    note.samples.append(sample.midi)
                    note.sample_times.append(sample.time)
                    note.rms_samples.append(sample.rms)
                    break

        def current_sung_midi(self) -> Optional[float]:
            return self.current_vocal_sample().midi

        def current_vocal_sample(self) -> VocalSample:
            if self.pitch.current_midi is not None:
                return VocalSample(
                    time=self.current_time,
                    midi=self.pitch.current_midi,
                    rms=self.pitch.current_rms,
                    confidence=self.pitch.current_confidence,
                )
            if not self.simulate:
                return VocalSample(time=self.current_time, midi=None, rms=self.pitch.current_rms, confidence=0.0)
            active = next((n for n in self.notes if n.start <= self.current_time <= n.end), None)
            if not active:
                return VocalSample(time=self.current_time, midi=None, rms=0.005, confidence=0.0)
            wobble = math.sin(self.current_time * 9.0) * 0.22
            miss_cycle = int(self.current_time / 7.0) % 5 == 3
            midi = active.midi + (1.6 if miss_cycle else wobble)
            rms = 0.055 + 0.018 * math.sin(self.current_time * 3.1) + 0.007 * math.sin(self.current_time * 11.0)
            return VocalSample(time=self.current_time, midi=midi, rms=max(0.008, rms), confidence=0.85)

        def judge_notes(self) -> None:
            changed = False
            for note in self.notes:
                if note.judged or self.current_time < note.end + 0.05:
                    continue
                note.judged = True
                changed = True
                if not note.samples:
                    note.result = "miss"
                    continue
                diff = float(np.median([abs(v - note.midi) for v in note.samples]))
                if diff <= PITCH_TOLERANCE_GREAT:
                    note.result = "perfect"
                    self.score_total += 100
                elif diff <= PITCH_TOLERANCE_GOOD:
                    note.result = "great"
                    self.score_total += 75
                else:
                    note.result = "off"
                    self.score_total += 35
            if changed:
                perfects = sum(1 for n in self.notes if n.result == "perfect")
                self.score_label.setText(f"综合 {self.scores.overall:.0f} | Perfect {perfects}")

        def update_scores(self) -> None:
            active_note = next((n for n in self.notes if n.start <= self.current_time <= n.end), None)
            recent = list(self.recent_samples)
            voiced_recent = [s for s in recent if s.midi is not None]
            judged = [n for n in self.notes if n.judged]

            self.scores.pitch = self.pitch_score(judged, active_note)
            self.scores.rhythm = self.rhythm_score(judged)
            self.scores.breath = self.breath_score(recent)
            self.scores.technique = self.technique_score(judged, active_note)
            self.scores.emotion = self.emotion_score(voiced_recent, judged)
            self.scores.overall = (
                self.scores.pitch * 0.35
                + self.scores.rhythm * 0.20
                + self.scores.breath * 0.15
                + self.scores.technique * 0.15
                + self.scores.emotion * 0.15
            )
            perfects = sum(1 for n in self.notes if n.result == "perfect")
            self.score_label.setText(f"综合 {self.scores.overall:.0f} | Perfect {perfects}")

        def pitch_score(self, judged: list[Note], active_note: Optional[Note]) -> float:
            values: list[float] = []
            for note in judged[-40:]:
                if note.result == "perfect":
                    values.append(100.0)
                elif note.result == "great":
                    values.append(82.0)
                elif note.result == "off":
                    values.append(42.0)
                elif note.result == "miss":
                    values.append(0.0)
            if active_note and active_note.samples:
                diff = abs(active_note.samples[-1] - active_note.midi)
                values.append(clamp(100.0 - diff * 42.0, 0.0, 100.0))
            return float(np.mean(values)) if values else 0.0

        def rhythm_score(self, judged: list[Note]) -> float:
            values: list[float] = []
            for note in judged[-40:]:
                if not note.sample_times:
                    values.append(0.0)
                    continue
                onset_error = abs(note.sample_times[0] - note.start)
                sustain_coverage = clamp(len(note.samples) * FPS_MS / 1000.0 / max(0.08, note.duration), 0.0, 1.0)
                onset_score = clamp(100.0 - onset_error * 170.0, 0.0, 100.0)
                values.append(onset_score * 0.75 + sustain_coverage * 25.0)
            return float(np.mean(values)) if values else 0.0

        def breath_score(self, recent: list[VocalSample]) -> float:
            active_recent = [s for s in recent if self.is_in_note(s.time)]
            if not active_recent:
                return 0.0
            voiced = [s for s in active_recent if s.midi is not None and s.rms >= 0.012]
            coverage = len(voiced) / max(1, len(active_recent))
            if not voiced:
                return 0.0
            rms_values = np.array([s.rms for s in voiced], dtype=float)
            mean_rms = float(np.mean(rms_values))
            stability = 1.0 - min(1.0, float(np.std(rms_values)) / max(0.01, mean_rms) * 1.25)
            strength = clamp((mean_rms - 0.012) / 0.06, 0.0, 1.0)
            return coverage * 58.0 + stability * 28.0 + strength * 14.0

        def technique_score(self, judged: list[Note], active_note: Optional[Note]) -> float:
            notes = [n for n in judged[-24:] if n.samples]
            if active_note and active_note.samples:
                notes.append(active_note)
            values: list[float] = []
            for note in notes:
                diffs = np.array([v - note.midi for v in note.samples], dtype=float)
                abs_err = float(np.median(np.abs(diffs)))
                control = clamp(100.0 - abs_err * 45.0, 0.0, 100.0)
                if note.duration >= 0.45 and len(diffs) >= 6:
                    variation = float(np.std(diffs))
                    vibrato = 100.0 - abs(variation - 0.35) * 90.0
                    values.append(control * 0.72 + clamp(vibrato, 35.0, 100.0) * 0.28)
                else:
                    values.append(control)
            return float(np.mean(values)) if values else 0.0

        def emotion_score(self, voiced_recent: list[VocalSample], judged: list[Note]) -> float:
            if len(voiced_recent) < 4:
                return 0.0
            midi_values = np.array([s.midi for s in voiced_recent if s.midi is not None], dtype=float)
            rms_values = np.array([s.rms for s in voiced_recent], dtype=float)
            pitch_motion = clamp(float(np.std(midi_values)) / 1.8, 0.0, 1.0)
            volume_motion = clamp(float(np.std(rms_values)) / max(0.012, float(np.mean(rms_values))) / 0.75, 0.0, 1.0)
            lyric_idx = current_lyric_index(self.lyrics, self.current_time) if self.lyrics else 0
            lyric_weight = 0.86 + 0.14 * clamp(lyric_idx / max(1, len(self.lyrics) - 1), 0.0, 1.0)
            base = 42.0 + pitch_motion * 30.0 + volume_motion * 28.0
            if judged:
                miss_rate = sum(1 for n in judged[-24:] if n.result == "miss") / max(1, min(24, len(judged)))
                base *= 1.0 - miss_rate * 0.35
            return clamp(base * lyric_weight, 0.0, 100.0)

        def is_in_note(self, sample_time: float) -> bool:
            return any(note.start <= sample_time <= note.end for note in self.notes)

        def build_replay_mix(self) -> None:
            out_dir = Path("output_recordings")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "replay_mix.wav"
            try:
                mix_to_wav(
                    accompaniment_path=self.accompaniment,
                    vocal_path=self.vocal_record_path,
                    out_path=out_path,
                    effect=self.current_effect,
                )
            except Exception as exc:
                self.status_label.setText(f"混音失败：{exc}")
                self.replay_mix_path = None
                return
            self.replay_mix_path = out_path

        def change_effect(self, effect: str) -> None:
            self.current_effect = effect
            if not self.replay_mode:
                return
            was_paused = self.paused
            start_at = self.current_time
            self.player.stop()
            self.build_replay_mix()
            if self.replay_mix_path and not was_paused:
                self.player.play(start_at, self.replay_mix_path)
                self.replay_started_at = time.perf_counter() - start_at
            self.status_label.setText(f"回放音效：{effect}")

        def save_mix(self) -> None:
            if not self.replay_mode:
                return
            song_name = clean_song_name(self.lyrics[0].text if self.lyrics else self.accompaniment.stem)
            default_name = f"{song_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.mp3"
            save_path, _ = QFileDialog.getSaveFileName(self, "保存演唱作品", default_name, "MP3 Audio (*.mp3)")
            if not save_path:
                return
            if not save_path.lower().endswith(".mp3"):
                save_path += ".mp3"
            wav_path = Path("output_recordings") / "save_mix.wav"
            try:
                mix_to_wav(self.accompaniment, self.vocal_record_path, wav_path, self.current_effect)
                encode_mp3(wav_path, Path(save_path))
            except Exception as exc:
                QMessageBox.critical(self, "保存失败", str(exc))
                return
            self.status_label.setText(f"已保存：{save_path}")

        def ai_tune(self) -> None:
            box = QMessageBox(self)
            box.setWindowTitle("AI修音")
            box.setText("选择修音方案")
            pyworld_btn = box.addButton("PyWorld", QMessageBox.ButtonRole.AcceptRole)
            ddsp_btn = box.addButton("DDSP", QMessageBox.ButtonRole.ActionRole)
            box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            chosen = box.clickedButton()
            if chosen == pyworld_btn:
                self.apply_ai_tune("pyworld")
            elif chosen == ddsp_btn:
                self.apply_ai_tune("ddsp")

        def apply_ai_tune(self, engine: str) -> None:
            if not self.vocal_record_path or not self.vocal_record_path.exists():
                QMessageBox.warning(self, "无法修音", "没有可用的人声录音。")
                return
            if engine == "pyworld":
                if not module_available("pyworld"):
                    QMessageBox.information(self, "需要安装 PyWorld", "请先安装：pip3 install pyworld\n安装后可用 PyWorld 提取 F0 并按目标 MIDI 做音高校正。")
                    return
                QMessageBox.information(self, "PyWorld 修音", "PyWorld 入口已就绪：当前版本保留原始录音，后续可在这里接入 harvest/dio + synthesize 的音高校正链路。")
            elif engine == "ddsp":
                if not module_available("ddsp"):
                    QMessageBox.information(self, "需要安装 DDSP", "请先安装 DDSP 相关依赖。\nDDSP 方案适合接入训练好的声学模型做更自然的音高校正与音色重建。")
                    return
                QMessageBox.information(self, "DDSP 修音", "DDSP 入口已就绪：当前版本保留原始录音，后续可在这里调用模型生成修音人声。")

        def midi_to_y(self, midi: float, top: float, height: float) -> float:
            span = max(1, self.max_midi - self.min_midi)
            return top + (self.max_midi - midi) / span * height

        def note_colors(self, note: Note) -> tuple[QColor, QColor]:
            if note.result == "perfect":
                return QColor("#12dc8b"), QColor("#b6ffe2")
            if note.result == "great":
                return QColor("#f7cc57"), QColor("#fff2aa")
            if note.result == "off":
                return QColor("#ff9b42"), QColor("#ffd2a4")
            if note.result == "miss":
                return QColor("#34424a"), QColor("#566772")
            if self.current_time > note.start:
                return QColor("#2b7c98"), QColor("#7fdcff")
            return QColor("#1f617a"), QColor("#65cef7")


def load_notes(path: Path) -> list[Note]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_notes = data.get("notes", data if isinstance(data, list) else [])
    notes: list[Note] = []
    for item in raw_notes:
        start = float(item.get("start_time", item.get("start", 0.0)))
        end = float(item.get("end_time", item.get("end", start)))
        midi = int(item.get("midi_note", item.get("midi", 60)))
        notes.append(Note(midi=midi, start=start, end=end, duration=max(0.0, end - start), name=item.get("note_name", "")))
    if not notes:
        raise ValueError(f"No notes found in {path}")
    return sorted(notes, key=lambda n: n.start)


def load_lrc(path: Path) -> list[LyricLine]:
    pattern = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?](.*)")
    lines: list[LyricLine] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            match = pattern.match(raw.strip())
            if not match:
                continue
            minute, second, frac, text = match.groups()
            frac_value = int((frac or "0").ljust(3, "0")[:3]) / 1000.0
            t = int(minute) * 60 + int(second) + frac_value
            text = text.strip()
            if text:
                lines.append(LyricLine(t, text))
    return sorted(lines, key=lambda line: line.time)


def current_lyric_index(lines: list[LyricLine], t: float) -> int:
    idx = 0
    for i, line in enumerate(lines):
        if line.time <= t:
            idx = i
        else:
            break
    return idx


def draw_split_text(p: QPainter, rect: QRectF, text: str, progress: float, font: QFont) -> None:
    p.setFont(font)
    metrics = p.fontMetrics()
    total_w = metrics.horizontalAdvance(text)
    x = rect.center().x() - total_w / 2
    y = rect.center().y() + (metrics.ascent() - metrics.descent()) / 2
    lit_until = x + total_w * progress
    for ch in text:
        cw = metrics.horizontalAdvance(ch)
        p.setPen(QColor("#f7cc57") if x + cw * 0.5 <= lit_until else QColor("#eef8ff"))
        p.drawText(QPointF(x, y), ch)
        x += cw


def draw_progress_text(p: QPainter, rect: QRectF, text: str, progress: float, font: QFont) -> None:
    draw_split_text(p, rect, text, progress, font)


def read_audio_mono(path: Path, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != target_sr:
        mono = resample_audio(mono, sr, target_sr)
        sr = target_sr
    return mono.astype(np.float32), sr


def write_audio_mono(path: Path, data: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(data, dtype=np.float32), sr)


def resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    if src_sr == dst_sr or len(samples) == 0:
        return samples
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(src_sr, dst_sr)
        return resample_poly(samples, dst_sr // gcd, src_sr // gcd)
    except Exception:
        src_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
        dst_len = max(1, int(len(samples) * dst_sr / src_sr))
        dst_x = np.linspace(0.0, 1.0, dst_len, endpoint=False)
        return np.interp(dst_x, src_x, samples)


def mix_to_wav(accompaniment_path: Path, vocal_path: Optional[Path], out_path: Path, effect: str) -> Path:
    acc, sr = read_audio_mono(accompaniment_path)
    if vocal_path and vocal_path.exists():
        vocal, _ = read_audio_mono(vocal_path, sr)
    else:
        vocal = np.zeros(0, dtype=np.float32)
    if len(vocal) < len(acc):
        vocal = np.pad(vocal, (0, len(acc) - len(vocal)))
    else:
        vocal = vocal[: len(acc)]
    vocal = apply_vocal_effect(vocal, sr, effect)
    mixed = acc * 0.72 + vocal * 0.95
    mixed = normalize_peak(mixed, 0.96)
    write_audio_mono(out_path, mixed, sr)
    return out_path


def apply_vocal_effect(vocal: np.ndarray, sr: int, effect: str) -> np.ndarray:
    vocal = np.asarray(vocal, dtype=np.float64)
    if len(vocal) == 0:
        return vocal
    if effect == "无":
        return normalize_peak(vocal, 0.82)
    if effect == "KTV":
        wet = add_echo(vocal, sr, [(0.11, 0.24), (0.23, 0.14)])
        return normalize_peak(wet * 1.08, 0.88)
    if effect == "录音棚":
        compressed = soft_compress(vocal, threshold=0.18, ratio=3.0)
        wet = add_echo(compressed, sr, [(0.055, 0.08), (0.12, 0.05)])
        return normalize_peak(wet, 0.86)
    if effect == "演唱会":
        wet = add_echo(vocal, sr, [(0.16, 0.30), (0.34, 0.20), (0.52, 0.12)])
        return normalize_peak(wet * 1.05, 0.9)
    if effect == "大厅":
        wet = add_echo(vocal, sr, [(0.08, 0.18), (0.19, 0.22), (0.37, 0.17), (0.71, 0.10)])
        return normalize_peak(wet, 0.88)
    if effect == "空灵":
        shimmer = add_echo(vocal, sr, [(0.21, 0.22), (0.43, 0.18), (0.86, 0.12)])
        airy = high_shelf(shimmer)
        return normalize_peak(airy * 0.95, 0.86)
    return normalize_peak(vocal, 0.82)


def add_echo(samples: np.ndarray, sr: int, taps: list[tuple[float, float]]) -> np.ndarray:
    out = np.array(samples, dtype=np.float64, copy=True)
    for delay_seconds, gain in taps:
        delay = int(delay_seconds * sr)
        if delay <= 0 or delay >= len(out):
            continue
        out[delay:] += samples[:-delay] * gain
    return out


def soft_compress(samples: np.ndarray, threshold: float, ratio: float) -> np.ndarray:
    sign = np.sign(samples)
    amp = np.abs(samples)
    over = amp > threshold
    amp[over] = threshold + (amp[over] - threshold) / ratio
    return sign * amp


def high_shelf(samples: np.ndarray) -> np.ndarray:
    if len(samples) < 3:
        return samples
    bright = np.array(samples, dtype=np.float64, copy=True)
    bright[1:] += (samples[1:] - samples[:-1]) * 0.35
    return bright


def normalize_peak(samples: np.ndarray, peak: float) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float64)
    current = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if current <= 1e-8:
        return samples.astype(np.float32)
    return (samples * min(1.0, peak / current)).astype(np.float32)


def encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("未找到 ffmpeg，无法导出 MP3。请先安装 ffmpeg。")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-q:a", "2", str(mp3_path)]
    subprocess.run(cmd, check=True)


def clean_song_name(name: str) -> str:
    base = name.split(" - ")[0].strip() or "演唱作品"
    return re.sub(r'[\\/:*?"<>|\\s]+', "_", base).strip("_") or "演唱作品"


def module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2 ** ((midi - 69.0) / 12.0))


def format_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def make_button(text: str, kind: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setProperty("kind", kind)
    btn.setCursor(Qt.PointingHandCursor)
    btn.setMinimumSize(104, 44)
    return btn


def pick_file(title: str, pattern: str) -> Optional[Path]:
    path, _ = QFileDialog.getOpenFileName(None, title, "", pattern)
    return Path(path) if path else None


def install_chinese_font(app: QApplication) -> None:
    font = QFont(CHINESE_FONT, 11)
    if CHINESE_FONT not in QFontDatabase.families():
        fallback = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
        fallback.setPointSize(11)
        app.setFont(fallback)
        return
    app.setFont(font)


APP_STYLE = f"""
QWidget {{
    background: #071018;
    color: #eef8ff;
    font-family: "{CHINESE_FONT}";
}}
#titleLabel {{
    color: #eef8ff;
    font-size: 22px;
    font-weight: 700;
}}
#statusLabel {{
    color: #9db0be;
    font-size: 13px;
}}
#scoreLabel {{
    color: #f7cc57;
    font-size: 16px;
    font-weight: 700;
}}
QPushButton {{
    border: 0;
    border-radius: 4px;
    padding: 10px 18px;
    font-size: 14px;
    font-weight: 700;
}}
QPushButton[kind="primary"] {{
    background: #00d18f;
    color: #03120d;
}}
QPushButton[kind="secondary"] {{
    background: #172635;
    color: #e8f4ff;
    border: 1px solid #456173;
}}
QPushButton[kind="danger"] {{
    background: #ff5d62;
    color: #fff8f8;
}}
QPushButton:hover {{
    border: 1px solid #9ee9ff;
}}
QComboBox {{
    background: #101f2b;
    color: #eef8ff;
    border: 1px solid #456173;
    border-radius: 4px;
    padding: 8px 12px;
    min-width: 104px;
    font-size: 14px;
    font-weight: 700;
}}
QComboBox QAbstractItemView {{
    background: #101f2b;
    color: #eef8ff;
    selection-background-color: #1f617a;
}}
"""


def main() -> int:
    if PYSIDE6_IMPORT_ERROR is not None:
        print("PySide6 is not installed. Install it with: pip install PySide6", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(description="Quanmin K Song style singing GUI")
    parser.add_argument("--accompaniment", "-a", type=Path, help="伴奏 wav 文件")
    parser.add_argument("--notes", "-n", type=Path, help="音准 midi_notes.json 文件")
    parser.add_argument("--lyrics", "-l", type=Path, help="歌词 lrc 文件")
    parser.add_argument("--simulate-pitch", action="store_true", help="没有麦克风库时用标准音高模拟实时游标")
    args = parser.parse_args()

    qt_app = QApplication(sys.argv)
    install_chinese_font(qt_app)

    accompaniment = args.accompaniment or pick_file("选择伴奏文件", "Audio (*.wav *.mp3 *.flac);;All (*)")
    notes = args.notes or pick_file("选择音准文件", "JSON (*.json);;All (*)")
    lyrics = args.lyrics or pick_file("选择歌词文件", "LRC (*.lrc);;All (*)")
    if not accompaniment or not notes or not lyrics:
        QMessageBox.critical(None, "缺少参数", "需要选择伴奏文件、音准 JSON 和歌词 LRC。")
        return 2

    try:
        window = KaraokeWindow(accompaniment, notes, lyrics, args.simulate_pitch)
    except Exception as exc:
        QMessageBox.critical(None, "启动失败", str(exc))
        return 1
    window.show()
    return qt_app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
