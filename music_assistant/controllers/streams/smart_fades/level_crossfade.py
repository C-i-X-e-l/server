"""Pure-NumPy level-triggered asymmetric crossfade engine for Smart Fades."""

from __future__ import annotations

import asyncio
import math
import sys
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any, Literal

from music_assistant.constants import CONF_PLAYER_QUEUES
from music_assistant.controllers.streams.constants import (
    CONF_LEVEL_CROSSFADE_FADE_IN_PCT,
    CONF_LEVEL_CROSSFADE_FADE_OUT_CURVE,
    CONF_LEVEL_CROSSFADE_LOOKAHEAD,
    CONF_LEVEL_CROSSFADE_MAX_OVERLAP,
    CONF_LEVEL_CROSSFADE_MIN_OVERLAP,
    CONF_LEVEL_CROSSFADE_MIN_TRACK_DURATION,
    CONF_LEVEL_CROSSFADE_PRESET,
    CONF_LEVEL_CROSSFADE_REFERENCE,
    CONF_LEVEL_CROSSFADE_SMOOTH_MS,
    CONF_LEVEL_CROSSFADE_TRIGGER_DB,
    CONF_LEVEL_CROSSFADE_TRIM_FALL_DB,
    CONF_LEVEL_CROSSFADE_TRIM_RISE_DB,
    DEFAULT_LEVEL_CROSSFADE_FADE_IN_PCT,
    DEFAULT_LEVEL_CROSSFADE_FADE_OUT_CURVE,
    DEFAULT_LEVEL_CROSSFADE_LOOKAHEAD,
    DEFAULT_LEVEL_CROSSFADE_MAX_OVERLAP,
    DEFAULT_LEVEL_CROSSFADE_MIN_OVERLAP,
    DEFAULT_LEVEL_CROSSFADE_MIN_TRACK_DURATION,
    DEFAULT_LEVEL_CROSSFADE_PRESET,
    DEFAULT_LEVEL_CROSSFADE_REFERENCE,
    DEFAULT_LEVEL_CROSSFADE_SMOOTH_MS,
    DEFAULT_LEVEL_CROSSFADE_TRIGGER_DB,
    DEFAULT_LEVEL_CROSSFADE_TRIM_FALL_DB,
    DEFAULT_LEVEL_CROSSFADE_TRIM_RISE_DB,
    LEVEL_CROSSFADE_PRESET_CUSTOM,
    LEVEL_CROSSFADE_SLIDER_KEYS,
)
from music_assistant.controllers.streams.smart_fades.fades import SmartFade
from music_assistant.controllers.streams.smart_fades.models import CrossfadeTimingInfo
from music_assistant.helpers.audio import iter_pcm_slices

if TYPE_CHECKING:
    import logging
    from collections.abc import AsyncGenerator

    import numpy as np
    import numpy.typing as npt
    from music_assistant_models.media_items import AudioFormat
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.mass import MusicAssistant

LevelReference = Literal["peak_relative", "absolute"]

_MIN_LINEAR = 1e-12
# Content above this level that lasts at least this long before the first loud hit is
# treated as part of the intro and never trimmed by leading silence removal.
_INTRO_GUARD_FLOOR_DB = -50.0
_INTRO_GUARD_MIN_MS = 250.0

_SCALE_S16 = float(1 << 15)
_SCALE_S24 = float(1 << 23)
_SCALE_S32 = float(1 << 31)
_NATIVE_F32_SPEC = "<f4" if sys.byteorder == "little" else ">f4"

# Maps normalized PCM format tokens to (numpy dtype spec or s24 marker, bytes_per_sample).
_PCM_FORMAT_TABLE: dict[str, tuple[str, int]] = {
    "f32le": ("<f4", 4),
    "pcm_f32le": ("<f4", 4),
    "f32be": (">f4", 4),
    "pcm_f32be": (">f4", 4),
    "f64le": ("<f8", 8),
    "pcm_f64le": ("<f8", 8),
    "f64be": (">f8", 8),
    "pcm_f64be": (">f8", 8),
    "s32le": ("<i4", 4),
    "pcm_s32le": ("<i4", 4),
    "s32be": (">i4", 4),
    "pcm_s32be": (">i4", 4),
    "s24le": ("s24le", 3),
    "pcm_s24le": ("s24le", 3),
    "s24be": ("s24be", 3),
    "pcm_s24be": ("s24be", 3),
    "s16le": ("<i2", 2),
    "pcm_s16le": ("<i2", 2),
    "s16be": (">i2", 2),
    "pcm_s16be": (">i2", 2),
    "u8": ("u1", 1),
    "pcm_u8": ("u1", 1),
}

LEVEL_CROSSFADE_PRESETS: dict[str, dict[str, Any]] = {
    # Radio-style default: incoming starts immediately at 100%, outgoing ramps down along a 1.7
    # curve across a level-triggered overlap bounded to 0.05..8.5s.
    "radio": {
        "auto_mix": True,
        "level_reference": "peak_relative",
        "trigger_db": -25.0,
        "lookahead_sec": 20.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -46.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -24.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 20.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 1.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.7,
        "min_overlap_sec": 0.05,
        "max_overlap_sec": 8.5,
        "min_track_duration_sec": 0.0,
    },
    # Balanced auto-mix: -3 dB cue, gentle 1.5 outgoing curve, 10s lookahead.
    "auto": {
        "auto_mix": True,
        "level_reference": "peak_relative",
        "trigger_db": -3.0,
        "lookahead_sec": 10.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -46.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -24.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 5.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 2.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.5,
        "min_overlap_sec": 0.0,
        "max_overlap_sec": 10.0,
        "min_track_duration_sec": 30.0,
    },
    # Fixed 5-second asymmetric crossfade (100% incoming, 1.75 outgoing curve).
    "classic_5s": {
        "auto_mix": True,
        "level_reference": "peak_relative",
        "trigger_db": -6.0,
        "lookahead_sec": 5.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -46.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -24.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 5.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 1.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.75,
        "min_overlap_sec": 5.0,
        "max_overlap_sec": 5.0,
        "min_track_duration_sec": 30.0,
    },
    # High-energy club mix: 16s lookahead, -3 dB cue, steeper 2.0 curve, tighter gap trim.
    "club": {
        "auto_mix": True,
        "level_reference": "peak_relative",
        "trigger_db": -3.0,
        "lookahead_sec": 16.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -18.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -12.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 50.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 1.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 2.0,
        "min_overlap_sec": 0.0,
        "max_overlap_sec": 12.0,
        "min_track_duration_sec": 30.0,
    },
    # Pure silence trimming with zero overlap between songs.
    "gap_killer": {
        "auto_mix": False,
        "level_reference": "peak_relative",
        "trigger_db": -46.0,
        "lookahead_sec": 5.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -24.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -18.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 50.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 1.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.0,
        "min_overlap_sec": 0.0,
        "max_overlap_sec": 0.0,
        "min_track_duration_sec": 0.0,
    },
    # Live concert playback: gap trim only with a 75s short-track guard.
    "live_music": {
        "auto_mix": False,
        "level_reference": "peak_relative",
        "trigger_db": -9.0,
        "lookahead_sec": 3.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -18.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -18.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 50.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 2.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.5,
        "min_overlap_sec": 0.0,
        "max_overlap_sec": 0.0,
        "min_track_duration_sec": 75.0,
    },
    # Tight variable-time cue (-1 dB) for long seamless overlaps.
    "variable_time": {
        "auto_mix": True,
        "level_reference": "peak_relative",
        "trigger_db": -1.0,
        "lookahead_sec": 10.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -24.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -18.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 5.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 2.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.5,
        "min_overlap_sec": 0.0,
        "max_overlap_sec": 10.0,
        "min_track_duration_sec": 30.0,
    },
    # Short 1-second continuous transition with linear fade-out.
    "continuous": {
        "auto_mix": True,
        "level_reference": "peak_relative",
        "trigger_db": -1.0,
        "lookahead_sec": 3.0,
        "trim_fall_enabled": True,
        "trim_fall_db": -46.0,
        "trim_rise_enabled": True,
        "trim_rise_db": -24.0,
        "max_in_trim_sec": 4.0,
        "smooth_ms": 5.0,
        "fade_in_time_pct": 0.0,
        "fade_in_start_level": 0.0,
        "fade_in_curve": 1.0,
        "fade_out_time_pct": 100.0,
        "fade_out_end_level": 0.0,
        "fade_out_curve": 1.0,
        "min_overlap_sec": 0.0,
        "max_overlap_sec": 1.0,
        "min_track_duration_sec": 30.0,
    },
}


@dataclass(slots=True)
class LevelCrossfadeConfig:
    """All tunable parameters for level-triggered asymmetric crossfading."""

    preset: str = DEFAULT_LEVEL_CROSSFADE_PRESET
    lookahead_sec: float = float(DEFAULT_LEVEL_CROSSFADE_LOOKAHEAD)
    max_overlap_sec: float = DEFAULT_LEVEL_CROSSFADE_MAX_OVERLAP
    min_overlap_sec: float = DEFAULT_LEVEL_CROSSFADE_MIN_OVERLAP
    min_track_duration_sec: float = float(DEFAULT_LEVEL_CROSSFADE_MIN_TRACK_DURATION)

    auto_mix: bool = True
    level_reference: LevelReference = DEFAULT_LEVEL_CROSSFADE_REFERENCE
    trigger_db: float = float(DEFAULT_LEVEL_CROSSFADE_TRIGGER_DB)
    envelope_window_ms: float = 200.0
    envelope_hop_ms: float = 10.0
    tail_reference_percentile: float = 95.0

    trim_fall_enabled: bool = True
    trim_fall_db: float = float(DEFAULT_LEVEL_CROSSFADE_TRIM_FALL_DB)
    trim_rise_enabled: bool = True
    trim_rise_db: float = float(DEFAULT_LEVEL_CROSSFADE_TRIM_RISE_DB)
    max_in_trim_sec: float = 4.0
    smooth_ms: float = float(DEFAULT_LEVEL_CROSSFADE_SMOOTH_MS)

    fade_in_time_pct: float = float(DEFAULT_LEVEL_CROSSFADE_FADE_IN_PCT)
    fade_in_start_level: float = 0.0
    fade_in_curve: float = 1.0
    fade_out_time_pct: float = 100.0
    fade_out_end_level: float = 0.0
    fade_out_curve: float = DEFAULT_LEVEL_CROSSFADE_FADE_OUT_CURVE

    soft_clip: bool = True

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        overrides: dict[str, Any] | None = None,
    ) -> LevelCrossfadeConfig:
        """
        Build a configuration from a named preset plus optional field overrides.

        :param preset_name: Key from ``LEVEL_CROSSFADE_PRESETS``.
        :param overrides: Optional mapping of dataclass field overrides.
        """
        key = preset_name.lower().strip()
        base = dict(LEVEL_CROSSFADE_PRESETS.get(key, LEVEL_CROSSFADE_PRESETS["radio"]))
        base["preset"] = key if key in LEVEL_CROSSFADE_PRESETS else DEFAULT_LEVEL_CROSSFADE_PRESET
        if overrides:
            valid_fields = {f.name for f in fields(cls)}
            base.update(
                {
                    name: value
                    for name, value in overrides.items()
                    if name in valid_fields and name != "preset"
                }
            )
        return cls(**base)

    def to_config_values(self) -> dict[str, Any]:
        """Return the Player Queues config key/value mapping for this preset."""
        return {
            CONF_LEVEL_CROSSFADE_LOOKAHEAD: round(max(3.0, min(30.0, self.lookahead_sec))),
            CONF_LEVEL_CROSSFADE_TRIGGER_DB: round(max(-48.0, min(-1.0, self.trigger_db))),
            CONF_LEVEL_CROSSFADE_REFERENCE: self.level_reference,
            CONF_LEVEL_CROSSFADE_MIN_OVERLAP: round(max(0.0, min(5.0, self.min_overlap_sec)), 2),
            CONF_LEVEL_CROSSFADE_MAX_OVERLAP: round(max(0.0, min(30.0, self.max_overlap_sec)), 2),
            CONF_LEVEL_CROSSFADE_FADE_OUT_CURVE: round(max(0.5, min(4.0, self.fade_out_curve)), 2),
            CONF_LEVEL_CROSSFADE_FADE_IN_PCT: round(max(0.0, min(100.0, self.fade_in_time_pct))),
            CONF_LEVEL_CROSSFADE_TRIM_FALL_DB: round(max(-60.0, min(-10.0, self.trim_fall_db))),
            CONF_LEVEL_CROSSFADE_TRIM_RISE_DB: round(max(-50.0, min(-6.0, self.trim_rise_db))),
            CONF_LEVEL_CROSSFADE_SMOOTH_MS: round(max(0.0, min(100.0, self.smooth_ms))),
            CONF_LEVEL_CROSSFADE_MIN_TRACK_DURATION: round(
                max(0.0, min(120.0, self.min_track_duration_sec))
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dict."""
        return asdict(self)


@dataclass(slots=True)
class LevelTransitionPlan:
    """Exact frame-level transition plan for one track boundary."""

    sample_rate: int
    total_out_frames: int
    pre_frames: int
    overlap_frames: int
    usable_out_frames: int
    trailing_silence_frames: int
    fadein_trim_frames: int
    tail_ref_db: float
    effective_trigger_db: float
    in_peak_db: float
    short_track_bypass: bool = False

    @property
    def pre_seconds(self) -> float:
        """Return duration in seconds played untouched before the overlap."""
        return self.pre_frames / self.sample_rate

    @property
    def overlap_seconds(self) -> float:
        """Return duration in seconds of the crossfade overlap."""
        return self.overlap_frames / self.sample_rate

    @property
    def trailing_silence_seconds(self) -> float:
        """Return duration in seconds of trailing silence removed from the outgoing tail."""
        return self.trailing_silence_frames / self.sample_rate

    @property
    def fadein_trim_seconds(self) -> float:
        """Return duration in seconds of leading silence removed from the incoming head."""
        return self.fadein_trim_frames / self.sample_rate


def db_to_linear(db: float) -> float:
    """
    Convert decibels to linear amplitude.

    :param db: Level in decibels.
    """
    return float(10.0 ** (db / 20.0))


def linear_to_db(linear: float) -> float:
    """
    Convert linear amplitude to decibels.

    :param linear: Non-negative linear amplitude.
    """
    return 20.0 * math.log10(max(float(linear), _MIN_LINEAR))


def pcm_bytes_per_sample(fmt: str) -> int:
    """
    Return the byte width of one PCM sample for a format token.

    :param fmt: Normalized PCM content-type token (e.g. ``pcm_f32le``).
    """
    key = fmt.strip().lower()
    if key not in _PCM_FORMAT_TABLE:
        raise ValueError(f"Unsupported PCM format: {fmt!r}")
    return _PCM_FORMAT_TABLE[key][1]


def decode_pcm(
    data: bytes | bytearray | memoryview,
    fmt: str,
    channels: int,
    *,
    copy: bool = True,
) -> npt.NDArray[np.float32]:
    """
    Decode raw interleaved PCM bytes into a float32 ``(frames, channels)`` array in ``[-1, 1]``.

    Trailing partial frames are dropped safely.

    :param data: Raw PCM bytes.
    :param fmt: PCM content-type token (e.g. ``pcm_f32le``, ``pcm_s16le``, ``pcm_s24le``).
    :param channels: Channel count of the interleaved audio.
    :param copy: When ``False``, allow returning a read-only zero-copy view for native float32.
    """
    import numpy as np  # noqa: PLC0415

    key = fmt.strip().lower()
    if key not in _PCM_FORMAT_TABLE:
        raise ValueError(f"Unsupported PCM format: {fmt!r}")
    dtype_spec, bps = _PCM_FORMAT_TABLE[key]
    fsize = bps * channels
    usable = (len(data) // fsize) * fsize
    if usable == 0:
        return np.empty((0, channels), dtype=np.float32)

    buf = memoryview(data)[:usable]

    if dtype_spec in ("s24le", "s24be"):
        # Pack 24-bit samples into the upper 3 bytes of int32 in L2-sized chunks so bit 31 is
        # already the sign bit; scaling by 2^-31 yields the exact float32 value with tiny RAM.
        n_samples = usable // 3
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_samples, 3)
        out = np.empty(n_samples, dtype=np.float32)
        chunk_samples = min(n_samples, 65536)
        padded = np.zeros((chunk_samples, 4), dtype=np.uint8)
        scale = np.float32(1.0 / (256.0 * _SCALE_S24))
        is_le = dtype_spec == "s24le"
        view_dtype = "<i4" if is_le else ">i4"
        for start in range(0, n_samples, chunk_samples):
            end = min(n_samples, start + chunk_samples)
            k = end - start
            if is_le:
                padded[:k, 1:] = raw[start:end]
            else:
                padded[:k, :3] = raw[start:end]
            sl = out[start:end]
            sl[:] = padded[:k].view(view_dtype).ravel()
            sl *= scale
        return out.reshape(-1, channels)

    if not copy and dtype_spec == _NATIVE_F32_SPEC:
        return np.frombuffer(buf, dtype=np.float32).reshape(-1, channels)

    arr = np.frombuffer(buf, dtype=np.dtype(dtype_spec))
    if dtype_spec in ("<f4", ">f4"):
        out = arr.astype(np.float32, copy=True)
    elif dtype_spec in ("<f8", ">f8"):
        out = arr.astype(np.float32)
    elif dtype_spec in ("<i4", ">i4"):
        out = arr.astype(np.float32)
        out *= np.float32(1.0 / _SCALE_S32)
    elif dtype_spec in ("<i2", ">i2"):
        out = arr.astype(np.float32)
        out *= np.float32(1.0 / _SCALE_S16)
    elif dtype_spec == "u1":
        out = arr.astype(np.float32)
        out -= np.float32(128.0)
        out *= np.float32(1.0 / 128.0)
    else:
        raise ValueError(f"Unhandled PCM dtype: {dtype_spec}")

    return out.reshape(-1, channels)


def encode_pcm(samples: npt.NDArray[np.float32], fmt: str) -> bytes:
    """
    Encode a float32 ``(frames, channels)`` array back into raw interleaved PCM bytes.

    :param samples: Float32 samples in ``[-1, 1]``.
    :param fmt: Target PCM content-type token.
    """
    import numpy as np  # noqa: PLC0415

    key = fmt.strip().lower()
    if key not in _PCM_FORMAT_TABLE:
        raise ValueError(f"Unsupported PCM format: {fmt!r}")
    if samples.size == 0:
        return b""

    dtype_spec, _ = _PCM_FORMAT_TABLE[key]

    if dtype_spec == _NATIVE_F32_SPEC:
        if samples.dtype == np.float32 and samples.flags.c_contiguous:
            return samples.tobytes()
        return np.ascontiguousarray(samples, dtype=np.float32).tobytes()
    if dtype_spec in ("<f4", ">f4", "<f8", ">f8"):
        return np.ascontiguousarray(samples, dtype=np.dtype(dtype_spec)).tobytes()

    flat = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(flat, np.float32(-1.0), np.float32(1.0))

    if dtype_spec in ("s24le", "s24be"):
        scaled = np.multiply(clipped, _SCALE_S24 - 1.0, dtype=np.float64)
        np.rint(scaled, out=scaled)
        np.clip(scaled, -0x800000, 0x7FFFFF, out=scaled)
        if dtype_spec == "s24le":
            return scaled.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        return scaled.astype(">i4").view(np.uint8).reshape(-1, 4)[:, 1:].tobytes()

    if dtype_spec in ("<i4", ">i4"):
        scaled = np.multiply(clipped, _SCALE_S32 - 1.0, dtype=np.float64)
        np.rint(scaled, out=scaled)
        np.clip(scaled, -2147483648.0, 2147483647.0, out=scaled)
        return scaled.astype(np.dtype(dtype_spec)).tobytes()

    if dtype_spec in ("<i2", ">i2"):
        clipped *= np.float32(_SCALE_S16 - 1.0)
        np.rint(clipped, out=clipped)
        np.clip(clipped, -32768.0, 32767.0, out=clipped)
        return clipped.astype(np.dtype(dtype_spec)).tobytes()

    if dtype_spec == "u1":
        clipped *= np.float32(127.0)
        clipped += np.float32(128.0)
        np.rint(clipped, out=clipped)
        np.clip(clipped, 0.0, 255.0, out=clipped)
        return clipped.astype(np.uint8).tobytes()

    raise ValueError(f"Unhandled PCM dtype: {dtype_spec}")


def detect_trailing_silence_cut(
    tail_samples: npt.NDArray[np.float32],
    sample_rate: int,
    cfg: LevelCrossfadeConfig,
) -> int:
    """
    Return the frame index where audible outgoing audio ends.

    :param tail_samples: Outgoing track tail array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :param cfg: Level crossfade configuration.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = int(tail_samples.shape[0])
    if not cfg.trim_fall_enabled or n_frames == 0:
        return n_frames

    abs_thresh = db_to_linear(cfg.trim_fall_db)
    if cfg.level_reference == "peak_relative":
        tail_peak = _array_peak(tail_samples)
        threshold = (
            max(db_to_linear(-64.0), min(abs_thresh, tail_peak * abs_thresh))
            if tail_peak > _MIN_LINEAR
            else abs_thresh
        )
    else:
        threshold = abs_thresh

    # Scan backward in L1-friendly 100 ms blocks without allocating a full-tail peak array.
    block = max(1, round(sample_rate * 0.100))
    n_blocks = math.ceil(n_frames / block)

    for block_idx in range(n_blocks - 1, -1, -1):
        start = block_idx * block
        end = min(n_frames, start + block)
        chunk = tail_samples[start:end]
        if _array_peak(chunk) >= threshold:
            above = np.flatnonzero(_mono_abs_peak(chunk) >= threshold)
            last_audible = start + int(above[-1]) + 1
            pad = round(sample_rate * (cfg.smooth_ms / 1000.0))
            return min(n_frames, last_audible + pad)

    return 0


def analyze_incoming_head(
    head_samples: npt.NDArray[np.float32],
    sample_rate: int,
    cfg: LevelCrossfadeConfig,
) -> tuple[float, float]:
    """
    Measure leading silence duration in seconds and peak level on the incoming track.

    :param head_samples: Incoming track prefix array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :param cfg: Level crossfade configuration.
    :return: ``(trim_seconds, head_peak_db)``.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = head_samples.shape[0]
    if n_frames == 0:
        return 0.0, -120.0

    head_peak = _array_peak(head_samples)
    head_peak_db = linear_to_db(head_peak)

    if not cfg.trim_rise_enabled or cfg.max_in_trim_sec <= 0.0:
        return 0.0, head_peak_db

    abs_thresh = db_to_linear(cfg.trim_rise_db)
    if cfg.level_reference == "peak_relative" and head_peak > _MIN_LINEAR:
        # Never raise the silence floor above the configured threshold, and lower it
        # proportionally for soft or volume-normalized intros down to -52 dBFS.
        threshold = max(db_to_linear(-52.0), min(abs_thresh, head_peak * abs_thresh))
    else:
        threshold = abs_thresh

    max_trim_frames = min(n_frames, round(sample_rate * cfg.max_in_trim_sec))
    block = max(1, round(sample_rate * 0.100))
    first_audible: int | None = None
    for start in range(0, max_trim_frames, block):
        end = min(max_trim_frames, start + block)
        chunk = head_samples[start:end]
        if _array_peak(chunk) >= threshold:
            above = np.flatnonzero(_mono_abs_peak(chunk) >= threshold)
            first_audible = start + int(above[0])
            break

    if first_audible is None:
        if head_peak < db_to_linear(-55.0):
            return max_trim_frames / sample_rate, head_peak_db
        return 0.0, head_peak_db

    # Intro guard: a soft intro (guitar, pad, piano) can sit below the threshold and then
    # look like silence once a loud first hit raises the peak. Stop trimming where sustained
    # audible content begins.
    guard_frames = max(1, round(sample_rate * (_INTRO_GUARD_MIN_MS / 1000.0)))
    if first_audible >= guard_frames:
        sustained = _first_sustained_frame(
            head_samples[:first_audible],
            db_to_linear(_INTRO_GUARD_FLOOR_DB),
            guard_frames,
        )
        if sustained is not None:
            first_audible = sustained

    pre_roll = round(sample_rate * (cfg.smooth_ms / 1000.0))
    cut_frame = max(0, first_audible - pre_roll)
    return cut_frame / sample_rate, head_peak_db


def plan_transition(
    tail_samples: npt.NDArray[np.float32],
    sample_rate: int,
    cfg: LevelCrossfadeConfig,
    *,
    max_fade_in_frames: int,
    fadein_trim_seconds: float = 0.0,
    in_peak_db: float = 0.0,
    out_track_duration_sec: float | None = None,
    in_track_duration_sec: float | None = None,
) -> LevelTransitionPlan:
    """
    Compute level-triggered transition cue points for one track boundary.

    :param tail_samples: Outgoing track tail array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :param cfg: Level crossfade configuration.
    :param max_fade_in_frames: Available incoming track frames.
    :param fadein_trim_seconds: Leading silence trimmed off the incoming track.
    :param in_peak_db: Peak level of the inspected incoming prefix in dBFS.
    :param out_track_duration_sec: Full outgoing track duration in seconds, if known.
    :param in_track_duration_sec: Full incoming track duration in seconds, if known.
    """
    import numpy as np  # noqa: PLC0415

    total_out = tail_samples.shape[0]
    usable_out = detect_trailing_silence_cut(tail_samples, sample_rate, cfg)
    trailing_silence = total_out - usable_out

    fadein_trim_frames = min(
        max(0, round(fadein_trim_seconds * sample_rate)),
        max(0, max_fade_in_frames),
    )

    short_track = cfg.min_track_duration_sec > 0.0 and (
        (out_track_duration_sec is not None and out_track_duration_sec < cfg.min_track_duration_sec)
        or (
            in_track_duration_sec is not None and in_track_duration_sec < cfg.min_track_duration_sec
        )
    )

    if usable_out == 0 or not cfg.auto_mix or short_track or cfg.max_overlap_sec <= 0.0:
        return LevelTransitionPlan(
            sample_rate=sample_rate,
            total_out_frames=total_out,
            pre_frames=usable_out,
            overlap_frames=0,
            usable_out_frames=usable_out,
            trailing_silence_frames=trailing_silence,
            fadein_trim_frames=fadein_trim_frames,
            tail_ref_db=-120.0,
            effective_trigger_db=cfg.trigger_db,
            in_peak_db=in_peak_db,
            short_track_bypass=short_track,
        )

    usable_audio = tail_samples[:usable_out]
    win_frames = max(1, round(sample_rate * (cfg.envelope_window_ms / 1000.0)))
    hop_frames = max(1, round(sample_rate * (cfg.envelope_hop_ms / 1000.0)))
    rms, centers = _windowed_rms(usable_audio, win_frames, hop_frames)

    if rms.size == 0:
        return LevelTransitionPlan(
            sample_rate=sample_rate,
            total_out_frames=total_out,
            pre_frames=usable_out,
            overlap_frames=0,
            usable_out_frames=usable_out,
            trailing_silence_frames=trailing_silence,
            fadein_trim_frames=fadein_trim_frames,
            tail_ref_db=-120.0,
            effective_trigger_db=cfg.trigger_db,
            in_peak_db=in_peak_db,
        )

    noise_floor = db_to_linear(cfg.trim_fall_db)
    audible_rms = rms[rms >= noise_floor]
    if audible_rms.size == 0:
        tail_ref_lin = float(np.max(rms))
    else:
        pct = min(100.0, max(50.0, cfg.tail_reference_percentile))
        tail_ref_lin = float(np.percentile(audible_rms, pct))
    tail_ref_db = linear_to_db(tail_ref_lin)

    if cfg.level_reference == "peak_relative":
        effective_floor_db = max(-64.0, min(cfg.trim_fall_db, tail_ref_db + cfg.trim_fall_db))
        effective_trigger_db = max(effective_floor_db, tail_ref_db + cfg.trigger_db)
    else:
        effective_trigger_db = max(cfg.trim_fall_db, cfg.trigger_db)
    trigger_lin = db_to_linear(effective_trigger_db)

    # Scan backward from the trimmed end for the last RMS window still above trigger_lin;
    # everything after it becomes the overlap so loud cold endings are not stepped on.
    above = np.flatnonzero(rms >= trigger_lin)
    if above.size == 0:
        cue_frame = 0
    else:
        last_idx = int(above[-1])
        cue_frame = min(usable_out, int(centers[last_idx]) + (win_frames // 2))

    raw_overlap = usable_out - cue_frame
    min_ov = round(cfg.min_overlap_sec * sample_rate)
    max_ov = round(cfg.max_overlap_sec * sample_rate)
    avail_in = max(0, max_fade_in_frames - fadein_trim_frames)

    overlap_frames = max(0, min(max(min_ov, raw_overlap), max_ov, usable_out, avail_in))
    pre_frames = usable_out - overlap_frames

    return LevelTransitionPlan(
        sample_rate=sample_rate,
        total_out_frames=total_out,
        pre_frames=pre_frames,
        overlap_frames=overlap_frames,
        usable_out_frames=usable_out,
        trailing_silence_frames=trailing_silence,
        fadein_trim_frames=fadein_trim_frames,
        tail_ref_db=tail_ref_db,
        effective_trigger_db=effective_trigger_db,
        in_peak_db=in_peak_db,
        short_track_bypass=False,
    )


def build_fade_out_curve(
    num_frames: int,
    cfg: LevelCrossfadeConfig,
    sample_rate: int,
) -> npt.NDArray[np.float32]:
    """
    Build the per-frame outgoing gain envelope across the overlap window.

    :param num_frames: Overlap length in PCM frames.
    :param cfg: Level crossfade configuration.
    :param sample_rate: Sample rate in Hz.
    """
    import numpy as np  # noqa: PLC0415

    if num_frames <= 0:
        return np.empty(0, dtype=np.float32)

    frac = min(1.0, max(0.0, cfg.fade_out_time_pct / 100.0))
    end_lvl = min(1.0, max(0.0, cfg.fade_out_end_level))
    curve_exp = max(0.1, cfg.fade_out_curve)

    fade_frames = round(num_frames * frac)
    if fade_frames <= 1:
        gain = np.ones(num_frames, dtype=np.float32)
        smooth_n = min(num_frames, max(1, round(sample_rate * (cfg.smooth_ms / 1000.0))))
        gain[-smooth_n:] = np.linspace(1.0, end_lvl, smooth_n, dtype=np.float32)
        return gain

    hold_frames = num_frames - fade_frames
    if curve_exp == 1.0:
        ramp = np.linspace(1.0, end_lvl, fade_frames, dtype=np.float32)
    else:
        ramp = np.linspace(1.0, 0.0, fade_frames, dtype=np.float32)
        if curve_exp == 2.0:
            ramp *= ramp
        else:
            np.power(ramp, np.float32(curve_exp), out=ramp)
        if end_lvl > 0.0:
            ramp *= np.float32(1.0 - end_lvl)
            ramp += np.float32(end_lvl)

    if hold_frames > 0:
        out = np.empty(num_frames, dtype=np.float32)
        out[:hold_frames] = 1.0
        out[hold_frames:] = ramp
        return out
    return ramp


def build_fade_in_curve(
    num_frames: int,
    cfg: LevelCrossfadeConfig,
    sample_rate: int,
    *,
    apply_cut_smoothing: bool = False,
) -> npt.NDArray[np.float32]:
    """
    Build the per-frame incoming gain envelope across the overlap window.

    :param num_frames: Overlap length in PCM frames.
    :param cfg: Level crossfade configuration.
    :param sample_rate: Sample rate in Hz.
    :param apply_cut_smoothing: Apply an anti-click ramp when leading silence was trimmed.
    """
    import numpy as np  # noqa: PLC0415

    if num_frames <= 0:
        return np.empty(0, dtype=np.float32)

    frac = min(1.0, max(0.0, cfg.fade_in_time_pct / 100.0))
    start_lvl = min(1.0, max(0.0, cfg.fade_in_start_level))
    curve_exp = max(0.1, cfg.fade_in_curve)

    fade_frames = round(num_frames * frac)
    if fade_frames <= 1:
        gain = np.ones(num_frames, dtype=np.float32)
        if apply_cut_smoothing and cfg.smooth_ms > 0.0:
            smooth_n = min(num_frames, max(1, round(sample_rate * (cfg.smooth_ms / 1000.0))))
            gain[:smooth_n] = np.linspace(0.0, 1.0, smooth_n, dtype=np.float32)
        return gain

    if curve_exp == 1.0:
        ramp = np.linspace(start_lvl, 1.0, fade_frames, dtype=np.float32)
    else:
        ramp = np.linspace(0.0, 1.0, fade_frames, dtype=np.float32)
        if curve_exp == 2.0:
            ramp *= ramp
        else:
            np.power(ramp, np.float32(curve_exp), out=ramp)
        if start_lvl > 0.0:
            ramp *= np.float32(1.0 - start_lvl)
            ramp += np.float32(start_lvl)

    tail_frames = num_frames - fade_frames
    if tail_frames > 0:
        out = np.empty(num_frames, dtype=np.float32)
        out[:fade_frames] = ramp
        out[fade_frames:] = 1.0
        return out
    return ramp


def soft_limit(
    samples: npt.NDArray[np.float32],
    knee: float = 0.95,
    ceiling: float = 0.999,
    *,
    in_place: bool = False,
) -> npt.NDArray[np.float32]:
    """
    Apply a transparent soft-clipper that is identity below ``knee`` and bounded by ``ceiling``.

    :param samples: Float32 audio array.
    :param knee: Linear amplitude threshold where soft saturation starts.
    :param ceiling: Asymptotic upper amplitude ceiling.
    :param in_place: Mutate ``samples`` in place when peaks exceed ``knee``.
    """
    import numpy as np  # noqa: PLC0415

    if samples.size == 0 or _array_peak(samples) <= knee:
        return samples
    out = samples if in_place else samples.copy()
    mask = (out > knee) | (out < -knee)
    hot = out[mask]
    knee32 = np.float32(knee)
    headroom32 = np.float32(ceiling - knee)
    limited = knee32 + headroom32 * np.tanh((np.abs(hot) - knee32) / headroom32)
    out[mask] = np.copysign(limited, hot)
    return out


def apply_micro_ramp_out(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    smooth_ms: float,
) -> npt.NDArray[np.float32]:
    """
    Apply an anti-click fade-out ramp to the end of a trimmed audio slice.

    :param samples: Audio array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :param smooth_ms: Ramp length in milliseconds.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = samples.shape[0]
    if n_frames == 0 or smooth_ms <= 0.0:
        return samples
    smooth_n = min(n_frames, max(1, round(sample_rate * (smooth_ms / 1000.0))))
    out = samples.copy()
    ramp = np.linspace(1.0, 0.0, smooth_n, dtype=np.float32)[:, np.newaxis]
    out[-smooth_n:] *= ramp
    return out


def apply_micro_ramp_in(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    smooth_ms: float,
) -> npt.NDArray[np.float32]:
    """
    Apply an anti-click fade-in ramp to the start of a trimmed audio slice.

    :param samples: Audio array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :param smooth_ms: Ramp length in milliseconds.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = samples.shape[0]
    if n_frames == 0 or smooth_ms <= 0.0:
        return samples
    smooth_n = min(n_frames, max(1, round(sample_rate * (smooth_ms / 1000.0))))
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, smooth_n, dtype=np.float32)[:, np.newaxis]
    out[:smooth_n] *= ramp
    return out


def mix_overlap_slice(
    out_overlap: npt.NDArray[np.float32],
    in_overlap: npt.NDArray[np.float32],
    out_gain: npt.NDArray[np.float32],
    in_gain: npt.NDArray[np.float32],
    *,
    use_soft_clip: bool = True,
) -> npt.NDArray[np.float32]:
    """
    Blend one aligned slice of the overlap using precomputed gain envelopes.

    :param out_overlap: Outgoing audio slice of shape ``(frames, channels)``.
    :param in_overlap: Incoming audio slice of shape ``(frames, channels)``.
    :param out_gain: Per-frame outgoing gain slice.
    :param in_gain: Per-frame incoming gain slice.
    :param use_soft_clip: Soft-limit peaks above 0.95 full-scale to avoid clipping.
    """
    import numpy as np  # noqa: PLC0415

    mixed = np.multiply(out_overlap, out_gain[:, np.newaxis])
    mixed += in_overlap * in_gain[:, np.newaxis]
    if use_soft_clip:
        soft_limit(mixed, in_place=True)
    return mixed.astype(np.float32, copy=False)


def level_crossfade_config_from_mass(mass: MusicAssistant) -> LevelCrossfadeConfig:
    """
    Build a ``LevelCrossfadeConfig`` from the live Player Queues settings.

    :param mass: The Music Assistant instance to read configuration from.
    """
    preset = (
        str(_get_raw_config(mass, CONF_LEVEL_CROSSFADE_PRESET, DEFAULT_LEVEL_CROSSFADE_PRESET))
        .lower()
        .strip()
        or DEFAULT_LEVEL_CROSSFADE_PRESET
    )
    lookahead = max(
        3.0,
        float(
            _get_raw_config(mass, CONF_LEVEL_CROSSFADE_LOOKAHEAD, DEFAULT_LEVEL_CROSSFADE_LOOKAHEAD)
        ),
    )
    max_overlap = min(
        lookahead,
        max(
            0.0,
            float(
                _get_raw_config(
                    mass, CONF_LEVEL_CROSSFADE_MAX_OVERLAP, DEFAULT_LEVEL_CROSSFADE_MAX_OVERLAP
                )
            ),
        ),
    )
    min_overlap = min(
        max_overlap,
        max(
            0.0,
            float(
                _get_raw_config(
                    mass, CONF_LEVEL_CROSSFADE_MIN_OVERLAP, DEFAULT_LEVEL_CROSSFADE_MIN_OVERLAP
                )
            ),
        ),
    )
    ref_raw = str(
        _get_raw_config(mass, CONF_LEVEL_CROSSFADE_REFERENCE, DEFAULT_LEVEL_CROSSFADE_REFERENCE)
    )
    ref: LevelReference = "absolute" if ref_raw == "absolute" else DEFAULT_LEVEL_CROSSFADE_REFERENCE

    base_preset = preset if preset in LEVEL_CROSSFADE_PRESETS else DEFAULT_LEVEL_CROSSFADE_PRESET
    cfg = LevelCrossfadeConfig.from_preset(
        base_preset,
        {
            "auto_mix": max_overlap > 0.0,
            "lookahead_sec": lookahead,
            "trigger_db": float(
                _get_raw_config(
                    mass, CONF_LEVEL_CROSSFADE_TRIGGER_DB, DEFAULT_LEVEL_CROSSFADE_TRIGGER_DB
                )
            ),
            "level_reference": ref,
            "min_overlap_sec": min_overlap,
            "max_overlap_sec": max_overlap,
            "fade_out_curve": max(
                0.1,
                float(
                    _get_raw_config(
                        mass,
                        CONF_LEVEL_CROSSFADE_FADE_OUT_CURVE,
                        DEFAULT_LEVEL_CROSSFADE_FADE_OUT_CURVE,
                    )
                ),
            ),
            "fade_in_time_pct": min(
                100.0,
                max(
                    0.0,
                    float(
                        _get_raw_config(
                            mass,
                            CONF_LEVEL_CROSSFADE_FADE_IN_PCT,
                            DEFAULT_LEVEL_CROSSFADE_FADE_IN_PCT,
                        )
                    ),
                ),
            ),
            "trim_fall_db": float(
                _get_raw_config(
                    mass, CONF_LEVEL_CROSSFADE_TRIM_FALL_DB, DEFAULT_LEVEL_CROSSFADE_TRIM_FALL_DB
                )
            ),
            "trim_rise_db": float(
                _get_raw_config(
                    mass, CONF_LEVEL_CROSSFADE_TRIM_RISE_DB, DEFAULT_LEVEL_CROSSFADE_TRIM_RISE_DB
                )
            ),
            "smooth_ms": max(
                0.0,
                float(
                    _get_raw_config(
                        mass, CONF_LEVEL_CROSSFADE_SMOOTH_MS, DEFAULT_LEVEL_CROSSFADE_SMOOTH_MS
                    )
                ),
            ),
            "min_track_duration_sec": max(
                0.0,
                float(
                    _get_raw_config(
                        mass,
                        CONF_LEVEL_CROSSFADE_MIN_TRACK_DURATION,
                        DEFAULT_LEVEL_CROSSFADE_MIN_TRACK_DURATION,
                    )
                ),
            ),
        },
    )
    cfg.preset = preset if preset in LEVEL_CROSSFADE_PRESETS else LEVEL_CROSSFADE_PRESET_CUSTOM
    return cfg


def sync_level_crossfade_config(mass: MusicAssistant, changed_keys: set[str]) -> str | None:
    """
    Keep the level-crossfade preset selector and slider values synchronized on save.

    When a slider is edited directly, switch the preset selector to ``custom``.
    When only the preset selector changes to a built-in preset, apply that preset's
    slider values immediately.

    :param mass: The Music Assistant instance whose config was updated.
    :param changed_keys: Set of changed config key paths from ``update_config``.
    """
    sliders_changed = any(f"values/{key}" in changed_keys for key in LEVEL_CROSSFADE_SLIDER_KEYS)
    preset_changed = f"values/{CONF_LEVEL_CROSSFADE_PRESET}" in changed_keys

    if sliders_changed:
        mass.config.set_raw_core_config_value(
            CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_PRESET, LEVEL_CROSSFADE_PRESET_CUSTOM
        )
        mass.config.save(immediate=True)
        return LEVEL_CROSSFADE_PRESET_CUSTOM

    if preset_changed:
        selected = (
            str(_get_raw_config(mass, CONF_LEVEL_CROSSFADE_PRESET, DEFAULT_LEVEL_CROSSFADE_PRESET))
            .strip()
            .lower()
        )
        if selected not in LEVEL_CROSSFADE_PRESETS:
            return None
        preset_cfg = LevelCrossfadeConfig.from_preset(selected)
        for key, value in preset_cfg.to_config_values().items():
            mass.config.set_raw_core_config_value(CONF_PLAYER_QUEUES, key, value)
        mass.config.save(immediate=True)
        return selected

    return None


class LevelCrossFade(SmartFade):
    """Pure-NumPy level-triggered asymmetric crossfade requiring no FFmpeg subprocess."""

    def __init__(
        self,
        logger: logging.Logger,
        config: LevelCrossfadeConfig,
        plan: LevelTransitionPlan,
        pcm_format: AudioFormat,
        fade_in_bytes_len: int,
    ) -> None:
        """
        Initialize a planned level-triggered crossfade.

        :param logger: Logger instance for transition diagnostics.
        :param config: Effective crossfade parameters.
        :param plan: Frame-exact transition plan for this boundary.
        :param pcm_format: Shared PCM format of both input buffers and output.
        :param fade_in_bytes_len: Expected incoming buffer length in bytes.
        """
        super().__init__(logger=logger)
        fmt_token = _pcm_format_token(pcm_format)
        fsize = pcm_bytes_per_sample(fmt_token) * pcm_format.channels
        self.config = config
        self.plan = plan
        self.pcm_format = pcm_format
        self.fmt_token = fmt_token
        self.frame_size = fsize
        self.crossfade_size = plan.overlap_frames * fsize

        fade_in_seconds = fade_in_bytes_len / pcm_format.pcm_sample_size
        post_seconds = max(0.0, fade_in_seconds - plan.fadein_trim_seconds - plan.overlap_seconds)
        self.timing_info = CrossfadeTimingInfo(
            pre_crossfade_duration=plan.pre_seconds,
            crossfade_duration=plan.overlap_seconds,
            fadein_trimmed_duration=plan.fadein_trim_seconds,
            post_crossfade_duration=post_seconds,
        )

    def build(
        self,
        fade_out_bytes_len: int,
        fade_in_bytes_len: int,
        pcm_format: AudioFormat,
    ) -> None:
        """No-op: plan and timing_info are already computed during construction."""

    def __repr__(self) -> str:
        """Return compact diagnostic representation of the planned transition."""
        p = self.plan
        return (
            f"<LevelCrossFade[{self.config.preset}]: "
            f"pre={p.pre_seconds:.2f}s overlap={p.overlap_seconds:.2f}s "
            f"out_trim={p.trailing_silence_seconds:.2f}s in_trim={p.fadein_trim_seconds:.2f}s "
            f"curve={self.config.fade_out_curve:.1f}>"
        )

    async def apply(
        self,
        fade_out_part: bytes,
        fade_in_part: bytes | AsyncGenerator[bytes],
        pcm_format: AudioFormat,
    ) -> AsyncGenerator[bytes]:
        """
        Stream PRE, blended overlap, and POST PCM chunks in pure NumPy.

        :param fade_out_part: Raw PCM bytes for the outgoing track's tail.
        :param fade_in_part: Raw PCM bytes or async generator for the incoming track's head.
        :param pcm_format: Audio format of both inputs and the output.
        """
        plan = self.plan
        fmt_token = _pcm_format_token(pcm_format)
        channels = int(pcm_format.channels)
        fsize = pcm_bytes_per_sample(fmt_token) * channels

        pre_bytes = (min(len(fade_out_part), plan.pre_frames * fsize) // fsize) * fsize
        overlap_bytes = (
            min(len(fade_out_part) - pre_bytes, plan.overlap_frames * fsize) // fsize
        ) * fsize
        actual_overlap_frames = overlap_bytes // fsize
        trim_in_bytes = plan.fadein_trim_frames * fsize

        fade_out_view = memoryview(fade_out_part)
        if actual_overlap_frames == 0:
            async for chunk in self._apply_zero_overlap(
                fade_out_view[:pre_bytes],
                fade_in_part,
                trim_in_bytes=trim_in_bytes,
                pcm_format=pcm_format,
            ):
                yield chunk
            return

        # Emit PRE completely bit-for-bit untouched in 1 s slices without copying the full tail.
        if pre_bytes > 0:
            slice_bytes = max(fsize, (pcm_format.pcm_sample_size // fsize) * fsize)
            for off in range(0, pre_bytes, slice_bytes):
                yield fade_out_part[off : min(pre_bytes, off + slice_bytes)]

        async for chunk in self._apply_overlap(
            fade_out_view[pre_bytes : pre_bytes + overlap_bytes],
            fade_in_part,
            trim_in_bytes=trim_in_bytes,
            pcm_format=pcm_format,
        ):
            yield chunk

    async def _apply_overlap(
        self,
        overlap_bytes: bytes | memoryview,
        fade_in_part: bytes | AsyncGenerator[bytes],
        *,
        trim_in_bytes: int,
        pcm_format: AudioFormat,
    ) -> AsyncGenerator[bytes]:
        """Blend overlapping outgoing and incoming PCM chunks and stream trailing POST audio."""
        cfg = self.config
        fmt_token = _pcm_format_token(pcm_format)
        channels = int(pcm_format.channels)
        sample_rate = int(pcm_format.sample_rate)
        fsize = pcm_bytes_per_sample(fmt_token) * channels

        out_overlap, g_in_prefix = await asyncio.to_thread(
            _prepare_overlap_arrays,
            overlap_bytes,
            fmt_token,
            channels,
            sample_rate,
            cfg,
            self.plan.fadein_trim_frames > 0,
        )
        actual_overlap_frames = out_overlap.shape[0]
        g_in_len = 0 if g_in_prefix is None else int(g_in_prefix.shape[0])

        trim_remaining = trim_in_bytes
        ov_pos = 0
        pending = bytearray()

        async for chunk in _iter_incoming(fade_in_part, pcm_format, slice_bytes=False):
            data = memoryview(chunk)

            if trim_remaining > 0:
                if len(data) <= trim_remaining:
                    trim_remaining -= len(data)
                    continue
                data = data[trim_remaining:]
                trim_remaining = 0

            if ov_pos < actual_overlap_frames:
                in_view, take_frames, trailing = _take_overlap_slice(
                    data, pending, fsize, actual_overlap_frames - ov_pos
                )
                if take_frames == 0:
                    continue

                g_in_slice = (
                    g_in_prefix[ov_pos : min(g_in_len, ov_pos + take_frames)]
                    if g_in_prefix is not None and ov_pos < g_in_len
                    else None
                )
                mixed_bytes = await asyncio.to_thread(
                    _blend_chunk_bytes,
                    out_overlap[ov_pos : ov_pos + take_frames],
                    in_view,
                    g_in_slice,
                    fmt_token,
                    channels,
                    cfg.soft_clip,
                )
                ov_pos += take_frames
                yield mixed_bytes

                post_chunk = _flush_post_remainder(
                    trailing, pending, fsize, done=ov_pos >= actual_overlap_frames
                )
                if post_chunk:
                    yield post_chunk
            elif pending:
                pending.extend(data)
                rem_bytes = (len(pending) // fsize) * fsize
                if rem_bytes > 0:
                    yield bytes(pending[:rem_bytes])
                    del pending[:rem_bytes]
            elif len(data) == len(chunk):
                yield chunk
            else:
                yield bytes(data)

        if ov_pos < actual_overlap_frames:
            tail_bytes = await asyncio.to_thread(
                _finish_outgoing_tail_bytes,
                out_overlap[ov_pos:],
                fmt_token,
            )
            yield tail_bytes

        if pending:
            rem_bytes = (len(pending) // fsize) * fsize
            if rem_bytes > 0:
                yield bytes(pending[:rem_bytes])

    async def _apply_zero_overlap(
        self,
        pre_chunk: bytes | memoryview,
        fade_in_part: bytes | AsyncGenerator[bytes],
        *,
        trim_in_bytes: int,
        pcm_format: AudioFormat,
    ) -> AsyncGenerator[bytes]:
        """Yield gap-trimmed outgoing and incoming audio when overlap is zero."""
        cfg = self.config
        fmt_token = _pcm_format_token(pcm_format)
        channels = int(pcm_format.channels)
        sample_rate = int(pcm_format.sample_rate)
        fsize = pcm_bytes_per_sample(fmt_token) * channels
        slice_bytes = max(fsize, (pcm_format.pcm_sample_size // fsize) * fsize)
        if pre_chunk and self.plan.trailing_silence_frames > 0 and cfg.smooth_ms > 0.0:
            smooth_frames = min(
                len(pre_chunk) // fsize,
                max(1, round(sample_rate * (cfg.smooth_ms / 1000.0))),
            )
            smooth_bytes = smooth_frames * fsize
            head_end = len(pre_chunk) - smooth_bytes
            for off in range(0, head_end, slice_bytes):
                yield bytes(pre_chunk[off : min(head_end, off + slice_bytes)])
            yield await asyncio.to_thread(
                _ramp_out_bytes,
                pre_chunk[head_end:],
                fmt_token,
                channels,
                sample_rate,
                cfg.smooth_ms,
            )
        elif pre_chunk:
            pre_len = len(pre_chunk)
            for off in range(0, pre_len, slice_bytes):
                yield bytes(pre_chunk[off : min(pre_len, off + slice_bytes)])

        trim_remaining = trim_in_bytes
        apply_rise_smooth = self.plan.fadein_trim_frames > 0 and cfg.smooth_ms > 0.0
        smooth_bytes_needed = (
            max(1, round(sample_rate * (cfg.smooth_ms / 1000.0))) * fsize
            if apply_rise_smooth
            else 0
        )
        smooth_buf = bytearray()

        async for chunk in _iter_incoming(fade_in_part, pcm_format, slice_bytes=True):
            data = memoryview(chunk)
            if trim_remaining > 0:
                if len(data) <= trim_remaining:
                    trim_remaining -= len(data)
                    continue
                data = data[trim_remaining:]
                trim_remaining = 0

            if smooth_bytes_needed > 0:
                smooth_buf.extend(data)
                if len(smooth_buf) < smooth_bytes_needed:
                    continue
                ramp_bytes = bytes(smooth_buf[:smooth_bytes_needed])
                yield await asyncio.to_thread(
                    _ramp_in_bytes, ramp_bytes, fmt_token, channels, sample_rate, cfg.smooth_ms
                )
                rest = bytes(smooth_buf[smooth_bytes_needed:])
                smooth_buf.clear()
                smooth_bytes_needed = 0
                if rest:
                    yield rest
            elif len(data) == len(chunk):
                yield chunk
            else:
                yield bytes(data)

        if smooth_buf:
            usable = (len(smooth_buf) // fsize) * fsize
            if usable > 0:
                yield await asyncio.to_thread(
                    _ramp_in_bytes,
                    bytes(smooth_buf[:usable]),
                    fmt_token,
                    channels,
                    sample_rate,
                    cfg.smooth_ms,
                )


async def build_level_crossfade(
    *,
    logger: logging.Logger,
    fade_in_streamdetails: StreamDetails,
    fade_out_streamdetails: StreamDetails,
    fade_out_data: bytes,
    fade_in_bytes_len: int,
    pcm_format: AudioFormat,
    config: LevelCrossfadeConfig,
) -> LevelCrossFade | None:
    """
    Build a ``LevelCrossFade`` for ``SmartFadesMixer``, or return ``None`` on error.

    :param logger: Logger instance for transition diagnostics.
    :param fade_in_streamdetails: Stream details for the incoming track.
    :param fade_out_streamdetails: Stream details for the outgoing track.
    :param fade_out_data: PCM buffer of the outgoing track's tail.
    :param fade_in_bytes_len: Expected incoming buffer length in bytes.
    :param pcm_format: Shared PCM format of both input buffers.
    :param config: Effective level-triggered crossfade configuration.
    """
    try:
        fadein_trim_sec, in_peak_db = await _peek_incoming_head(
            fade_in_streamdetails, config, logger
        )
        out_dur = (
            float(fade_out_streamdetails.duration) if fade_out_streamdetails.duration else None
        )
        in_dur = float(fade_in_streamdetails.duration) if fade_in_streamdetails.duration else None

        effective_cfg, plan = await asyncio.to_thread(
            _plan_from_tail_bytes,
            fade_out_data,
            pcm_format,
            fade_in_bytes_len,
            config,
            fadein_trim_sec,
            in_peak_db,
            out_dur,
            in_dur,
        )

        fade = LevelCrossFade(
            logger=logger,
            config=effective_cfg,
            plan=plan,
            pcm_format=pcm_format,
            fade_in_bytes_len=fade_in_bytes_len,
        )
        logger.debug(
            "Built level crossfade [%s/%s]: out_trim=%.2fs in_trim=%.2fs "
            "ref=%.1fdB trig=%.1fdB -> overlap=%.2fs (pre=%.2fs, in_fade=%.0f%%, out_curve=%.1f%s)",
            effective_cfg.preset,
            effective_cfg.level_reference,
            plan.trailing_silence_seconds,
            plan.fadein_trim_seconds,
            plan.tail_ref_db,
            plan.effective_trigger_db,
            plan.overlap_seconds,
            plan.pre_seconds,
            effective_cfg.fade_in_time_pct,
            effective_cfg.fade_out_curve,
            ", short-track-bypass" if plan.short_track_bypass else "",
        )
    except Exception as err:  # noqa: BLE001 - falls back cleanly to StandardCrossFade
        logger.warning(
            "Level crossfade build failed: %s, falling back to standard crossfade",
            err,
        )
        return None
    return fade


def _get_raw_config(mass: MusicAssistant, key: str, default: Any) -> Any:
    """Read a Player Queues core config value with fallback to ``default``."""
    val = mass.config.get_raw_core_config_value(CONF_PLAYER_QUEUES, key, default)
    return default if val is None else val


def _pcm_format_token(pcm_format: AudioFormat) -> str:
    """Extract normalized PCM format string from a Music Assistant ``AudioFormat``."""
    return pcm_format.content_type.value.lower()


def _array_peak(samples: npt.NDArray[np.float32]) -> float:
    """Return global maximum absolute amplitude with zero temporary allocations."""
    if samples.size == 0:
        return 0.0
    return max(-float(samples.min()), float(samples.max()))


def _mono_abs_peak(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Return per-frame maximum absolute amplitude across channels."""
    import numpy as np  # noqa: PLC0415

    if samples.ndim == 1:
        return np.abs(samples)
    return np.max(np.abs(samples), axis=1)


def _windowed_rms(
    samples: npt.NDArray[np.float32],
    window_frames: int,
    hop_frames: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Compute sliding RMS envelope in O(N) using cache-friendly hop energy accumulation."""
    import numpy as np  # noqa: PLC0415

    n_frames = int(samples.shape[0])
    if n_frames == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)

    win = max(1, min(window_frames, n_frames))
    hop = max(1, hop_frames)
    channels = 1 if samples.ndim == 1 else int(samples.shape[1])

    # Fast exact path: when win is an integer multiple of hop (standard 200 ms / 10 ms),
    # compute per-hop energy directly with einsum (zero intermediate sample-rate allocation)
    # and prefix-sum only the ~2k hop energies in float64.
    if win % hop == 0 and n_frames >= win:
        k = win // hop
        n_hops = n_frames // hop
        block_width = hop * channels
        blocks = samples[: n_hops * hop].reshape(n_hops, block_width)
        hop_energy = np.einsum("ij,ij->i", blocks, blocks).astype(np.float64)
        csum = np.empty(n_hops + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(hop_energy, out=csum[1:])
        mean_sq = np.maximum(0.0, (csum[k:] - csum[:-k]) / float(win * channels))
        rms = np.sqrt(mean_sq).astype(np.float32)
        centers = np.arange(0, n_hops - k + 1, dtype=np.int64) * hop + (win // 2)
        return rms, centers

    # General chunked prefix-sum fallback when win is not an exact multiple of hop.
    csum = np.empty(n_frames + 1, dtype=np.float64)
    csum[0] = 0.0
    chunk_frames = 65536
    acc = 0.0
    for start in range(0, n_frames, chunk_frames):
        end = min(n_frames, start + chunk_frames)
        blk = samples[start:end]
        sq = (
            np.square(blk).astype(np.float64)
            if blk.ndim == 1
            else np.mean(np.square(blk), axis=1, dtype=np.float64)
        )
        np.cumsum(sq, out=csum[start + 1 : end + 1])
        if acc != 0.0:
            csum[start + 1 : end + 1] += acc
        acc = float(csum[end])

    starts = np.arange(0, n_frames - win + 1, hop, dtype=np.int64)
    if starts.size == 0:
        starts = np.array([0], dtype=np.int64)
    ends = starts + win
    mean_sq = np.maximum(0.0, (csum[ends] - csum[starts]) / float(win))
    rms = np.sqrt(mean_sq).astype(np.float32)
    centers = starts + (win // 2)
    return rms, centers


def _first_sustained_frame(
    samples: npt.NDArray[np.float32],
    floor: float,
    min_frames: int,
) -> int | None:
    """Return the first frame index where 10 ms peak blocks stay above ``floor`` for ``min_frames``."""
    import numpy as np  # noqa: PLC0415

    block = max(1, min_frames // 25)
    n_blocks = int(samples.shape[0]) // block
    if n_blocks == 0:
        return None
    channels = 1 if samples.ndim == 1 else int(samples.shape[1])
    blocks = samples[: n_blocks * block].reshape(n_blocks, block * channels)
    block_peaks = np.maximum(-blocks.min(axis=1), blocks.max(axis=1))
    need = max(1, math.ceil(min_frames / block))
    run = 0
    for idx, loud in enumerate((block_peaks >= floor).tolist()):
        run = run + 1 if loud else 0
        if run >= need:
            return (idx - need + 1) * block
    return None


async def _peek_incoming_head(
    fade_in_streamdetails: StreamDetails,
    cfg: LevelCrossfadeConfig,
    logger: logging.Logger,
) -> tuple[float, float]:
    """Non-destructively inspect the incoming ``AudioBuffer`` for leading silence."""
    if not cfg.trim_rise_enabled or cfg.max_in_trim_sec <= 0.0:
        return 0.0, 0.0
    if fade_in_streamdetails.seek_position:
        return 0.0, 0.0

    audio_buffer = fade_in_streamdetails.buffer
    if audio_buffer is None or not hasattr(audio_buffer, "read_chunk_for_analysis"):
        return 0.0, 0.0
    buf_fmt = getattr(audio_buffer, "pcm_format", None)
    if buf_fmt is None:
        return 0.0, 0.0

    try:
        fmt_token = _pcm_format_token(buf_fmt)
        channels = int(buf_fmt.channels)
        sample_rate = int(buf_fmt.sample_rate)
    except Exception as err:  # noqa: BLE001 - optional inspection only
        logger.debug("Level crossfade cannot inspect incoming format: %s", err)
        return 0.0, 0.0

    max_chunks = max(1, math.ceil(cfg.max_in_trim_sec) + 1)
    resident = int(getattr(audio_buffer, "seconds_available", 0))
    chunks_to_read = max(1, min(max_chunks, resident if resident > 0 else 2))

    raw_chunks = bytearray()
    for idx in range(chunks_to_read):
        timeout = 0.35 if idx >= resident else 0.1
        try:
            chunk = await asyncio.wait_for(
                audio_buffer.read_chunk_for_analysis(idx), timeout=timeout
            )
        except Exception:  # noqa: BLE001 - bounded best-effort peek
            break
        if not chunk:
            break
        raw_chunks.extend(chunk)

    if not raw_chunks:
        return 0.0, 0.0

    try:
        return await asyncio.to_thread(
            _analyze_incoming_bytes, raw_chunks, fmt_token, channels, sample_rate, cfg
        )
    except Exception as err:  # noqa: BLE001 - optional inspection only
        logger.debug("Level crossfade incoming head analysis failed: %s", err)
        return 0.0, 0.0


def _analyze_incoming_bytes(
    raw_bytes: bytes | bytearray,
    fmt_token: str,
    channels: int,
    sample_rate: int,
    cfg: LevelCrossfadeConfig,
) -> tuple[float, float]:
    """Decode incoming PCM bytes and analyze leading silence (worker-thread helper)."""
    head_arr = decode_pcm(raw_bytes, fmt_token, channels, copy=False)
    return analyze_incoming_head(head_arr, sample_rate, cfg)


def _plan_from_tail_bytes(
    fade_out_data: bytes,
    pcm_format: AudioFormat,
    fade_in_bytes_len: int,
    config: LevelCrossfadeConfig,
    fadein_trim_sec: float,
    in_peak_db: float,
    out_dur: float | None,
    in_dur: float | None,
) -> tuple[LevelCrossfadeConfig, LevelTransitionPlan]:
    """Decode outgoing tail bytes and compute the transition plan (worker-thread helper)."""
    fmt_token = _pcm_format_token(pcm_format)
    channels = int(pcm_format.channels)
    sample_rate = int(pcm_format.sample_rate)
    fsize = pcm_bytes_per_sample(fmt_token) * channels
    tail_samples = decode_pcm(fade_out_data, fmt_token, channels, copy=False)
    tail_seconds = tail_samples.shape[0] / float(sample_rate) if sample_rate > 0 else 0.0
    effective_cfg = config
    if tail_seconds > 0.0 and config.max_overlap_sec > tail_seconds:
        effective_cfg = LevelCrossfadeConfig.from_preset(
            config.preset,
            {**config.to_dict(), "max_overlap_sec": tail_seconds},
        )
        effective_cfg.preset = config.preset
    plan = plan_transition(
        tail_samples,
        sample_rate,
        effective_cfg,
        max_fade_in_frames=fade_in_bytes_len // fsize,
        fadein_trim_seconds=fadein_trim_sec,
        in_peak_db=in_peak_db,
        out_track_duration_sec=out_dur,
        in_track_duration_sec=in_dur,
    )
    return effective_cfg, plan


def _prepare_overlap_arrays(
    overlap_bytes: bytes | memoryview,
    fmt_token: str,
    channels: int,
    sample_rate: int,
    cfg: LevelCrossfadeConfig,
    apply_cut_smoothing: bool,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32] | None]:
    """Pre-fade outgoing overlap audio in place and compute only the non-unity incoming gain prefix."""
    import numpy as np  # noqa: PLC0415

    out_overlap = decode_pcm(overlap_bytes, fmt_token, channels, copy=True)
    n_frames = int(out_overlap.shape[0])
    if n_frames == 0:
        return out_overlap, None
    g_out = build_fade_out_curve(n_frames, cfg, sample_rate)
    out_overlap *= g_out[:, np.newaxis]

    frac = min(1.0, max(0.0, cfg.fade_in_time_pct / 100.0))
    fade_frames = round(n_frames * frac)
    if fade_frames <= 1:
        if apply_cut_smoothing and cfg.smooth_ms > 0.0:
            smooth_n = min(n_frames, max(1, round(sample_rate * (cfg.smooth_ms / 1000.0))))
            return out_overlap, np.linspace(0.0, 1.0, smooth_n, dtype=np.float32)
        return out_overlap, None

    g_in = build_fade_in_curve(
        n_frames,
        cfg,
        sample_rate,
        apply_cut_smoothing=apply_cut_smoothing,
    )
    return out_overlap, g_in[:fade_frames]


def _blend_chunk_bytes(
    out_slice: npt.NDArray[np.float32],
    in_bytes: bytes | memoryview,
    g_in_slice: npt.NDArray[np.float32] | None,
    fmt_token: str,
    channels: int,
    use_soft_clip: bool,
) -> bytes:
    """Decode incoming chunk, blend in place into pre-faded outgoing slice, and re-encode."""
    import numpy as np  # noqa: PLC0415

    in_slice = decode_pcm(in_bytes, fmt_token, channels, copy=False)
    if g_in_slice is None or g_in_slice.size == 0:
        out_slice += in_slice
    elif g_in_slice.shape[0] < in_slice.shape[0]:
        k = int(g_in_slice.shape[0])
        out_slice[:k] += in_slice[:k] * g_in_slice[:, np.newaxis]
        out_slice[k:] += in_slice[k:]
    else:
        out_slice += in_slice * g_in_slice[:, np.newaxis]
    if use_soft_clip:
        soft_limit(out_slice, in_place=True)
    return encode_pcm(out_slice, fmt_token)


def _finish_outgoing_tail_bytes(
    out_tail: npt.NDArray[np.float32],
    fmt_token: str,
) -> bytes:
    """Encode any remaining pre-faded outgoing overlap frames if incoming audio ended early."""
    return encode_pcm(out_tail, fmt_token)


def _ramp_out_bytes(
    raw: bytes | memoryview,
    fmt_token: str,
    channels: int,
    sample_rate: int,
    smooth_ms: float,
) -> bytes:
    """Apply an anti-click fade-out ramp to raw PCM bytes (worker-thread helper)."""
    arr = decode_pcm(raw, fmt_token, channels, copy=False)
    return encode_pcm(apply_micro_ramp_out(arr, sample_rate, smooth_ms), fmt_token)


def _ramp_in_bytes(
    raw: bytes | memoryview,
    fmt_token: str,
    channels: int,
    sample_rate: int,
    smooth_ms: float,
) -> bytes:
    """Apply an anti-click fade-in ramp to raw PCM bytes (worker-thread helper)."""
    arr = decode_pcm(raw, fmt_token, channels, copy=False)
    return encode_pcm(apply_micro_ramp_in(arr, sample_rate, smooth_ms), fmt_token)


def _take_overlap_slice(
    data: memoryview,
    pending: bytearray,
    fsize: int,
    remaining_frames: int,
) -> tuple[bytes | memoryview, int, memoryview | None]:
    """Slice frame-aligned incoming overlap bytes without copying when ``pending`` is empty."""
    if pending:
        pending.extend(data)
        avail_frames = len(pending) // fsize
        if avail_frames == 0:
            return b"", 0, None
        take_frames = min(avail_frames, remaining_frames)
        take_bytes = take_frames * fsize
        in_view: bytes | memoryview = bytes(pending[:take_bytes])
        del pending[:take_bytes]
        return in_view, take_frames, None

    avail_frames = len(data) // fsize
    if avail_frames == 0:
        pending.extend(data)
        return b"", 0, None
    take_frames = min(avail_frames, remaining_frames)
    take_bytes = take_frames * fsize
    trailing = data[take_bytes:] if take_bytes < len(data) else None
    return data[:take_bytes], take_frames, trailing


def _flush_post_remainder(
    trailing: memoryview | None,
    pending: bytearray,
    fsize: int,
    *,
    done: bool,
) -> bytes:
    """Stash unaligned overlap remainder or flush aligned POST bytes once overlap finishes."""
    if trailing is not None:
        if not done:
            pending.extend(trailing)
            return b""
        rem_bytes = (len(trailing) // fsize) * fsize
        if rem_bytes < len(trailing):
            pending.extend(trailing[rem_bytes:])
        return bytes(trailing[:rem_bytes]) if rem_bytes > 0 else b""

    if done and pending:
        rem_bytes = (len(pending) // fsize) * fsize
        if rem_bytes > 0:
            out = bytes(pending[:rem_bytes])
            del pending[:rem_bytes]
            return out
    return b""


async def _iter_incoming(
    fade_in_part: bytes | AsyncGenerator[bytes],
    pcm_format: AudioFormat,
    *,
    slice_bytes: bool,
) -> AsyncGenerator[bytes]:
    """Iterate incoming PCM chunks uniformly whether supplied as bytes or an async generator."""
    if isinstance(fade_in_part, (bytes, bytearray, memoryview)):
        raw = bytes(fade_in_part)
        if slice_bytes:
            for pcm_slice in iter_pcm_slices(raw, pcm_format, 1000):
                yield pcm_slice
        else:
            yield raw
    else:
        async for chunk in fade_in_part:
            if chunk:
                yield chunk
