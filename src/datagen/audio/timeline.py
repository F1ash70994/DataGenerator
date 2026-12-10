from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from datagen.audio.ops import apply_fade, db_to_linear, soft_limit


@dataclass
class TimelineClip:
    track: str
    samples: np.ndarray  # mono float32
    start_ms: int
    gain_db: float = 0.0
    fade_in_ms: int = 0
    fade_out_ms: int = 0


class Timeline:
    """Reusable multi-track audio timeline composer.

    Shared foundation for Full-Duplex (Ch0=User, Ch1=Assistant) as well as
    future multi-track audio datasets (TS-ASR, Diarization, Podcasts, etc.).
    """

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._clips: list[TimelineClip] = []

    def add_clip(
        self,
        track: str,
        samples: np.ndarray,
        start_ms: int,
        gain_db: float = 0.0,
        fade_in_ms: int = 0,
        fade_out_ms: int = 0,
    ) -> tuple[int, int]:
        """Place a mono clip on `track` at `start_ms`. Returns exact (start_ms, end_ms)."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1).astype(np.float32)
        start_ms = max(0, int(start_ms))
        self._clips.append(
            TimelineClip(
                track=track,
                samples=arr,
                start_ms=start_ms,
                gain_db=gain_db,
                fade_in_ms=fade_in_ms,
                fade_out_ms=fade_out_ms,
            )
        )
        dur_ms = int(round(len(arr) * 1000.0 / self.sample_rate))
        return start_ms, start_ms + dur_ms

    @property
    def duration_ms(self) -> int:
        end_ms = 0
        for clip in self._clips:
            clip_end = clip.start_ms + int(round(len(clip.samples) * 1000.0 / self.sample_rate))
            if clip_end > end_ms:
                end_ms = clip_end
        return end_ms

    def _total_samples(self, tail_ms: int = 0) -> int:
        return max(1, int(round((self.duration_ms + max(0, tail_ms)) * self.sample_rate / 1000.0)))

    def render_track(self, track: str, total_samples: int | None = None, tail_ms: int = 0) -> np.ndarray:
        n_total = total_samples if total_samples is not None else self._total_samples(tail_ms=tail_ms)
        buf = np.zeros(n_total, dtype=np.float32)

        for clip in self._clips:
            if clip.track != track or len(clip.samples) == 0:
                continue
            wav = clip.samples
            if clip.fade_in_ms > 0 or clip.fade_out_ms > 0:
                wav = apply_fade(wav, self.sample_rate, clip.fade_in_ms, clip.fade_out_ms)
            if clip.gain_db != 0.0:
                wav = wav * db_to_linear(clip.gain_db)

            start_idx = int(round(clip.start_ms * self.sample_rate / 1000.0))
            end_idx = min(n_total, start_idx + len(wav))
            if start_idx < n_total and end_idx > start_idx:
                buf[start_idx:end_idx] += wav[: end_idx - start_idx]

        return buf

    def render_tracks(self, track_names: list[str], tail_ms: int = 200) -> np.ndarray:
        """Render ordered tracks as a multi-channel array of shape (N, len(track_names))."""
        n_total = self._total_samples(tail_ms=tail_ms)
        channels = [self.render_track(name, total_samples=n_total) for name in track_names]
        return np.stack(channels, axis=1).astype(np.float32)

    def render_mono(self, track_names: list[str] | None = None, tail_ms: int = 200) -> np.ndarray:
        """Mix specified (or all) tracks into a single mono waveform with soft peak limiting."""
        names = track_names if track_names is not None else sorted({c.track for c in self._clips})
        n_total = self._total_samples(tail_ms=tail_ms)
        mix = np.zeros(n_total, dtype=np.float32)
        for name in names:
            mix += self.render_track(name, total_samples=n_total)
        return soft_limit(mix, ceiling=0.98)
