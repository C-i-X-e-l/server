"""Pure-NumPy PCM conversion, loudness analysis, transition planning, and gain curves."""

from __future__ import annotations

import asyncio
import math
import sys
from typing import TYPE_CHECKING, Final

from music_assistant.controllers.streams.smart_fades.level_crossfade.config import (
    LevelCrossfadeConfig,
    LevelTransitionPlan,
    TailLift,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    import numpy.typing as npt

# Lower bound to prevent math.log10(0) when converting digital silence to decibels.
_MIN_LINEAR: Final[float] = 1e-12

# Sliding RMS loudness envelope geometry (200 ms window advancing in 10 ms hops) and
# percentile used as each outgoing tail's peak-relative reference loudness.
ENVELOPE_WINDOW_MS: Final[float] = 200.0
ENVELOPE_HOP_MS: Final[float] = 10.0
TAIL_REFERENCE_PERCENTILE: Final[float] = 95.0

# Dead-silence trimming thresholds (peak-relative) and anti-click edge ramp length.
TRIM_FALL_DB: Final[float] = -46.0
TRIM_RISE_DB: Final[float] = -24.0
MAX_IN_TRIM_SEC: Final[float] = 4.0
SMOOTH_MS: Final[float] = 20.0

# Quiet-intro protection: if incoming audio stays continuously above -50 dBFS for at
# least 250 ms before the first loud beat, treat it as a musical intro (acoustic guitar,
# piano, ambient pad) and stop trimming leading silence there.
_INTRO_GUARD_FLOOR_DB: Final[float] = -50.0
_INTRO_GUARD_MIN_MS: Final[float] = 250.0

# Whole-track loudness meter geometry: measures 100 ms blocks while a track plays so a
# 30-45 s recorded fade-out still measures its drop against the body of the song rather
# than only the already-faded last 20 s tail.
TRACK_METER_BLOCK_SEC: Final[float] = 0.1
TRACK_METER_MIN_HEARD_SEC: Final[float] = 5.0
TRACK_METER_AUDIBLE_FLOOR_DB: Final[float] = -60.0
TRACK_METER_PERCENTILE: Final[float] = 65.0

# Quiet-intro tuck under cold endings and fade-outs: when the incoming song opens more
# than 20 dB below normal level, start the quiet opening underneath the outgoing ending
# (up to 10 s) so there is no dead energy gap between songs. On fade-outs, keep the
# tucked opening at least 3 dB below the outgoing track's pre-cue level and back off by
# 0.1 s so quiet closing vocals stay clear.
QUIET_OPENING_DROP_DB: Final[float] = 20.0
MAX_INTRO_TUCK_SEC: Final[float] = 10.0
OPENING_PEEK_MAX_SEC: Final[int] = 45
_INTRO_TUCK_FADEOUT_MARGIN_SEC: Final[float] = 0.1
_INTRO_TUCK_FADEOUT_HEADROOM_DB: Final[float] = 3.0

# Ending classification: distinguishes abrupt stops from recorded fade-outs and codas.
_ENDING_DROP_DB: Final[float] = 9.0
_FADE_OUT_FALL_DB: Final[float] = 4.0
_FADE_OUT_MAX_RISE_DB: Final[float] = 1.5
_COMEBACK_RISE_DB: Final[float] = 4.0
_COMEBACK_DROP_DB: Final[float] = 13.0

# Musical ending refinements applied on top of the sliding RMS envelope:
# 1. Cold-stop echo guard: let a short <= 0.5 s snare/reverb echo clear on abrupt stops.
_COLD_ENDING_WINDOW_SEC: Final[float] = 1.0
_ECHO_DROP_DB: Final[float] = 20.0
_MAX_ECHO_HOLD_SEC: Final[float] = 0.5

# 2. Ringing final chord lead-in: when the last <= 5 s smoothly decays from -5 dB with
#    no new note attacks (< 3 dB rise), allow up to 0.85 s earlier entry.
_RING_DROP_DB: Final[float] = 5.0
_RING_MAX_SEC: Final[float] = 5.0
_RING_LEAD_SEC: Final[float] = 0.85
_NEW_NOTE_RISE_DB: Final[float] = 3.0

# 3. Standalone closing hit (e.g. final gong): protect 3.5-6.0 s of ring-out and optionally
#    apply a smooth peak-safe gain lift (up to +8 dB, strictly under -1 dBFS).
_HIT_RISE_DB: Final[float] = 15.0
_HIT_FLOOR_REL_DB: Final[float] = -30.0
_HIT_RING_MIN_SEC: Final[float] = 3.5
_HIT_RING_MAX_SEC: Final[float] = 6.0
_HIT_MAX_FADE_SEC: Final[float] = 4.0
_HIT_MAX_LIFT_DB: Final[float] = 8.0
_HIT_MIN_LIFT_DB: Final[float] = 1.0
_HIT_LIFT_DB_PER_SEC: Final[float] = 1.0
_HIT_PEAK_CEILING_DB: Final[float] = -1.0

# 4. Opportunistic vocal-phrase guard: when Smart Fades vocal probabilities are already
#    present in the database, wait up to 2.0 s for an active vocal phrase at the cue point
#    to finish (both on abrupt endings and audible fade-outs).
_VOCAL_PROB_THRESHOLD: Final[float] = 0.5
_MAX_VOCAL_HOLD_SEC: Final[float] = 2.0
_VOCAL_AUDIBLE_REL_DB: Final[float] = -35.0
_VOCAL_AUDIBLE_ABS_DB: Final[float] = -55.0

# 5. Pure-NumPy phrase resurgence hysteresis: when waiting for a deep fade-out
#    (trigger <= -15 dB), if an audible syllable or closing phrase dips briefly and then
#    surges back up by >= 3 dB to within 3 dB of the trigger inside 2.0 s, hold the cue
#    past that burst so a knife-edge level threshold does not clip a final sung word.
_PHRASE_GUARD_MAX_TRIGGER_DB: Final[float] = -15.0
_PHRASE_GUARD_WINDOW_SEC: Final[float] = 2.0
_PHRASE_GUARD_MARGIN_DB: Final[float] = 3.0
_PHRASE_GUARD_RISE_DB: Final[float] = 3.0
_PHRASE_GUARD_RELEASE_DROP_DB: Final[float] = 5.0
_PHRASE_GUARD_DIP_MIN_SEC: Final[float] = 0.05
_PHRASE_GUARD_DIP_MAX_SEC: Final[float] = 0.50

# 6. Spectral voice detector fallback (pure NumPy, no ML): on abrupt stops with no stored
#    Smart Fades vocal data, inspect 500 ms after the cue with an FFT. An unaccompanied
#    closing word has little bass (20-200 Hz < -3 dB) and speech highs (5-16 kHz > -27 dB);
#    hold up to 1.0 s until it decays 6 dB below the trigger.
_VOICE_MAX_BASS_DB: Final[float] = -3.0
_VOICE_MIN_HIGHS_DB: Final[float] = -27.0
_VOICE_HEARD_SEC: Final[float] = 0.5
_MAX_SPECTRAL_VOICE_HOLD_SEC: Final[float] = 1.0
_SPECTRAL_VOICE_DROP_DB: Final[float] = 6.0

# Transparent soft-clipper parameters keeping summed overlap peaks below full scale.
SOFT_LIMIT_KNEE: Final[float] = 0.95
SOFT_LIMIT_CEILING: Final[float] = 0.999

# Integer PCM full-scale denominators (2^(bits - 1)) used to normalize to [-1.0, 1.0].
_SCALE_S16: Final[float] = float(1 << 15)
_SCALE_S24: Final[float] = float(1 << 23)
_SCALE_S32: Final[float] = float(1 << 31)
_NATIVE_F32_SPEC: Final[str] = "<f4" if sys.byteorder == "little" else ">f4"

# Little-endian PCM formats used by Music Assistant's internal audio pipeline.
_PCM_FORMAT_TABLE: Final[dict[str, tuple[str, int]]] = {
    "f32le": ("<f4", 4),
    "pcm_f32le": ("<f4", 4),
    "s32le": ("<i4", 4),
    "pcm_s32le": ("<i4", 4),
    "s24le": ("s24le", 3),
    "pcm_s24le": ("s24le", 3),
    "s16le": ("<i2", 2),
    "pcm_s16le": ("<i2", 2),
}


def db_to_linear(db: float) -> float:
    """
    Convert decibels to linear amplitude.

    :param db: Level in decibels (0 dB = 1.0 full scale, -6 dB ~= 0.5, -20 dB = 0.1).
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

    :param data: Raw PCM bytes. Trailing partial frames are dropped safely.
    :param fmt: PCM content-type token (``pcm_f32le``, ``pcm_s32le``, ``pcm_s24le``, ``pcm_s16le``).
    :param channels: Channel count of the interleaved audio.
    :param copy: When ``False``, allow returning a read-only zero-copy view for native float32.
    """
    import numpy as np  # noqa: PLC0415

    key = fmt.strip().lower()
    if key not in _PCM_FORMAT_TABLE:
        raise ValueError(f"Unsupported PCM format: {fmt!r}")
    dtype_spec, bps = _PCM_FORMAT_TABLE[key]
    frame_bytes = bps * channels
    usable = (len(data) // frame_bytes) * frame_bytes
    if usable == 0:
        return np.empty((0, channels), dtype=np.float32)

    buf = memoryview(data)[:usable]

    if dtype_spec == "s24le":
        return _decode_s24le(buf, channels)

    # Fast zero-copy path for read-only analysis of native float32 (Music Assistant's
    # default internal pipeline format): avoids allocating a duplicate 20-second array.
    if not copy and dtype_spec == _NATIVE_F32_SPEC:
        return np.frombuffer(buf, dtype=np.float32).reshape(-1, channels)

    arr = np.frombuffer(buf, dtype=np.dtype(dtype_spec))
    if dtype_spec == "<f4":
        out = arr.astype(np.float32, copy=True)
    elif dtype_spec == "<i4":
        out = arr.astype(np.float32)
        out *= np.float32(1.0 / _SCALE_S32)
    elif dtype_spec == "<i2":
        out = arr.astype(np.float32)
        out *= np.float32(1.0 / _SCALE_S16)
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
    if dtype_spec == "<f4":
        return np.ascontiguousarray(samples, dtype=np.dtype("<f4")).tobytes()

    # Clamp floating-point samples into [-1, 1] before quantizing to integer PCM so
    # values cannot wrap around from +max to -max (digital wrap distortion).
    flat = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(flat, np.float32(-1.0), np.float32(1.0))

    if dtype_spec == "s24le":
        return _encode_s24le(clipped)

    if dtype_spec == "<i4":
        # Use float64 here because float32 only has 24 bits of mantissa precision.
        scaled = np.multiply(clipped, _SCALE_S32 - 1.0, dtype=np.float64)
        np.rint(scaled, out=scaled)
        np.clip(scaled, -2147483648.0, 2147483647.0, out=scaled)
        return scaled.astype(np.dtype("<i4")).tobytes()

    if dtype_spec == "<i2":
        clipped *= np.float32(_SCALE_S16 - 1.0)
        np.rint(clipped, out=clipped)
        np.clip(clipped, -32768.0, 32767.0, out=clipped)
        return clipped.astype(np.dtype("<i2")).tobytes()

    raise ValueError(f"Unhandled PCM dtype: {dtype_spec}")


def detect_trailing_silence_cut(
    tail_samples: npt.NDArray[np.float32],
    sample_rate: int,
) -> int:
    """
    Return the frame index where audible outgoing audio ends.

    :param tail_samples: Outgoing track tail array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = int(tail_samples.shape[0])
    if n_frames == 0:
        return 0

    threshold = _resolve_silence_threshold(
        TRIM_FALL_DB, peak_amp=_array_peak(tail_samples), floor_db=-64.0
    )

    # Walk backward from the end in 100 ms chunks so we stop immediately on the last audible
    # sound without allocating a full-tail copy. Keep a small SMOOTH_MS safety pad so the
    # cut does not clip the very last decay samples.
    block = max(1, round(sample_rate * 0.100))
    n_blocks = math.ceil(n_frames / block)
    for block_idx in range(n_blocks - 1, -1, -1):
        start = block_idx * block
        end = min(n_frames, start + block)
        chunk = tail_samples[start:end]
        if _array_peak(chunk) >= threshold:
            above = np.flatnonzero(_mono_abs_peak(chunk) >= threshold)
            last_audible = start + int(above[-1]) + 1
            pad = round(sample_rate * (SMOOTH_MS / 1000.0))
            return min(n_frames, last_audible + pad)

    return 0


def analyze_incoming_head(
    head_samples: npt.NDArray[np.float32],
    sample_rate: int,
) -> tuple[float, float]:
    """
    Measure leading silence duration in seconds and peak level on the incoming track.

    :param head_samples: Incoming track prefix array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :return: ``(trim_seconds, head_peak_db)``.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = head_samples.shape[0]
    if n_frames == 0:
        return 0.0, -120.0

    head_peak = _array_peak(head_samples)
    head_peak_db = linear_to_db(head_peak)

    # Lower the silence floor proportionally for quiet or ReplayGain-normalized intros
    # (clamped at -52 dBFS) while never raising it above TRIM_RISE_DB.
    threshold = _resolve_silence_threshold(TRIM_RISE_DB, peak_amp=head_peak, floor_db=-52.0)

    max_trim_frames = min(n_frames, round(sample_rate * MAX_IN_TRIM_SEC))
    block = max(1, round(sample_rate * 0.100))
    first_audible: int | None = None
    for start in range(0, max_trim_frames, block):
        end = min(max_trim_frames, start + block)
        chunk = head_samples[start:end]
        if _array_peak(chunk) >= threshold:
            above = np.flatnonzero(_mono_abs_peak(chunk) >= threshold)
            first_audible = start + int(above[0])
            break

    # Nothing exceeded the threshold within MAX_IN_TRIM_SEC: trim the full window if it is
    # dead silence (<-55 dBFS), or trim only leading silence up to the start of any sustained
    # quiet musical intro (> -50 dBFS for >= 250 ms) inside that window.
    guard_frames = max(1, round(sample_rate * (_INTRO_GUARD_MIN_MS / 1000.0)))
    if first_audible is None:
        if _array_peak(head_samples[:max_trim_frames]) < db_to_linear(-55.0):
            return max_trim_frames / sample_rate, head_peak_db
        sustained = _first_sustained_frame(
            head_samples[:max_trim_frames],
            db_to_linear(_INTRO_GUARD_FLOOR_DB),
            guard_frames,
        )
        if sustained is None:
            return 0.0, head_peak_db
        first_audible = sustained
    elif first_audible >= guard_frames:
        # Intro guard: a delicate opening (solo acoustic guitar, soft piano) can sit below
        # `threshold` when a loud first drum hit sets `head_peak` high. Before trimming up to
        # `first_audible`, check for any continuous >=250 ms audio above -50 dBFS and stop there.
        sustained = _first_sustained_frame(
            head_samples[:first_audible],
            db_to_linear(_INTRO_GUARD_FLOOR_DB),
            guard_frames,
        )
        if sustained is not None:
            first_audible = sustained

    # Back off by SMOOTH_MS pre-roll so the attack transient of the first note stays intact.
    pre_roll = round(sample_rate * (SMOOTH_MS / 1000.0))
    cut_frame = max(0, first_audible - pre_roll)
    return cut_frame / sample_rate, head_peak_db


class TrackLevelMeter:
    """
    Lightweight streaming RMS loudness tracker for a playing track.

    Accumulates 100 ms block power measurements across the entire song so a track with a
    long fade-out (longer than the 20 s tail buffer) still computes its trigger level
    relative to the full body of the song rather than only the already-faded tail.
    """

    def __init__(self, fmt_token: str, sample_rate: int, channels: int) -> None:
        """
        Initialize a streaming track loudness meter.

        :param fmt_token: Normalized PCM format token (e.g. ``pcm_f32le``).
        :param sample_rate: Sample rate in Hz.
        :param channels: Channel count of the interleaved PCM stream.
        """
        self._fmt_token = fmt_token
        self._channels = max(1, int(channels))
        self._block_frames = max(1, round(sample_rate * TRACK_METER_BLOCK_SEC))
        self._block_bytes = self._block_frames * self._channels * pcm_bytes_per_sample(fmt_token)
        self._pending = bytearray()
        self._block_levels_db: list[float] = []

    def add(self, chunk: bytes) -> None:
        """Measure complete 100 ms blocks synchronously from a raw PCM chunk."""
        if not chunk:
            return
        self._pending.extend(chunk)
        usable = (len(self._pending) // self._block_bytes) * self._block_bytes
        if usable == 0:
            return
        payload = bytes(self._pending[:usable])
        del self._pending[:usable]
        self._block_levels_db.extend(
            _measure_block_levels_db(payload, self._fmt_token, self._channels, self._block_frames)
        )

    async def add_async(self, chunk: bytes) -> None:
        """Measure complete 100 ms blocks off the asyncio event loop."""
        if not chunk:
            return
        self._pending.extend(chunk)
        usable = (len(self._pending) // self._block_bytes) * self._block_bytes
        if usable == 0:
            return
        payload = bytes(self._pending[:usable])
        del self._pending[:usable]
        levels = await asyncio.to_thread(
            _measure_block_levels_db,
            payload,
            self._fmt_token,
            self._channels,
            self._block_frames,
        )
        self._block_levels_db.extend(levels)

    @property
    def heard_seconds(self) -> float:
        """Return total audio duration accumulated in seconds."""
        return len(self._block_levels_db) * TRACK_METER_BLOCK_SEC

    @property
    def usual_level_db(self) -> float | None:
        """Return representative song-body RMS loudness in dBFS, or ``None`` if too short."""
        return self.compensated_usual_level_db()

    def compensated_usual_level_db(
        self,
        gain_at: Callable[[float], float] | None = None,
    ) -> float | None:
        """
        Return representative song-body RMS loudness aligned to the outgoing tail's gain.

        When dynamic volume normalization ramps a track's gain partway through playback,
        passing ``gain_at(heard_seconds)`` shifts earlier 100 ms blocks onto the final
        gain scale of the tail so mid-song normalization adjustments do not skew the cue.

        :param gain_at: Optional callable mapping elapsed heard seconds to applied gain in dB.
        """
        import numpy as np  # noqa: PLC0415

        if self.heard_seconds < TRACK_METER_MIN_HEARD_SEC:
            return None
        arr = np.asarray(self._block_levels_db, dtype=np.float64)
        if gain_at is not None and arr.size > 0:
            centers = (np.arange(arr.size, dtype=np.float64) + 0.5) * TRACK_METER_BLOCK_SEC
            gains = np.asarray([float(gain_at(t)) for t in centers.tolist()], dtype=np.float64)
            tail_gain = float(gain_at(self.heard_seconds))
            if np.isfinite(gains).all() and math.isfinite(tail_gain):
                arr = arr - gains + tail_gain
        audible = arr[arr >= TRACK_METER_AUDIBLE_FLOOR_DB]
        if audible.size < max(1, round(TRACK_METER_MIN_HEARD_SEC / TRACK_METER_BLOCK_SEC / 2)):
            return None
        return float(np.percentile(audible, TRACK_METER_PERCENTILE))


def calibrate_stored_usual_level(
    stored_rms_energy: list[float],
    track_duration: float,
    tail_rms_db: npt.NDArray[np.float64],
    tail_times: npt.NDArray[np.float64],
    tail_duration: float,
) -> float | None:
    """
    Calibrate a stored whole-track RMS curve onto the live PCM scale of the outgoing tail.

    Stored analysis rows from Smart Fades can sit on a different loudness scale than
    ReplayGain/EBU-R128 normalized playback audio. Comparing overlapping bins in the tail
    recovers the exact dB offset between the two so the song's body percentile aligns with
    the live tail envelope.
    """
    import numpy as np  # noqa: PLC0415

    if not stored_rms_energy or track_duration <= 0.0 or tail_rms_db.size == 0:
        return None
    stored_arr = np.asarray(stored_rms_energy, dtype=np.float64)
    if stored_arr.size < 10 or not np.isfinite(stored_arr).all() or (stored_arr < 0.0).any():
        return None

    stored_db = 20.0 * np.log10(np.maximum(stored_arr, 1e-6))
    bin_dur = track_duration / float(stored_db.size)
    tail_start = track_duration - tail_duration
    tail_power = np.power(10.0, tail_rms_db / 10.0)

    offsets: list[tuple[float, float]] = []
    first_bin = max(0, int(tail_start / bin_dur) + 2)
    for idx in range(first_bin, stored_db.size - 1):
        left = idx * bin_dur - tail_start
        mask = (tail_times >= left) & (tail_times <= left + bin_dur + (ENVELOPE_HOP_MS / 1000.0))
        if mask.any():
            live_db = 10.0 * math.log10(max(float(tail_power[mask].mean()), _MIN_LINEAR))
            offsets.append((float(stored_db[idx]), live_db - float(stored_db[idx])))
    if len(offsets) < 10:
        return None

    # Use the loudest third of overlapping bins so quiet noise-floor bins never skew the offset.
    loudest = sorted(offsets)[-max(10, len(offsets) // 3) :]
    median_offset = float(np.median([off for _, off in loudest]))
    audible_stored = stored_db[stored_db >= float(np.max(stored_db)) - 45.0]
    if audible_stored.size == 0:
        return None
    return float(np.percentile(audible_stored, TRACK_METER_PERCENTILE)) + median_offset


def measure_quiet_opening_seconds(
    head_samples: npt.NDArray[np.float32],
    sample_rate: int,
    trim_seconds: float,
    reference_db: float,
    *,
    ceiling_db: float | None = None,
    stored_rms_energy: list[float] | None = None,
    stored_track_duration: float | None = None,
) -> float:
    """
    Return how long the trimmed incoming opening stays more than 20 dB below normal level.

    When stored whole-track RMS analysis is available for the incoming track, calibrates its
    usual level directly onto the buffered head PCM. Otherwise compares against ``reference_db``
    (the outgoing song's usual loudness on normalized playback, capped above the incoming
    prefix's own 65th percentile so loud intros never tuck). An optional ``ceiling_db`` caps
    the threshold lower on deep fade-outs so the tucked intro never masks quiet closing audio.
    """
    import numpy as np  # noqa: PLC0415

    if head_samples.shape[0] == 0 or sample_rate <= 0 or not math.isfinite(reference_db):
        return 0.0

    trim_frames = min(head_samples.shape[0], max(0, round(trim_seconds * sample_rate)))
    trimmed = head_samples[trim_frames:]
    if trimmed.shape[0] == 0:
        return 0.0

    win_frames = max(1, round(sample_rate * 0.050))
    hop_frames = max(1, round(sample_rate * (ENVELOPE_HOP_MS / 1000.0)))
    rms, centers = _windowed_rms(trimmed, win_frames, hop_frames)
    if rms.size == 0:
        return 0.0

    rms_db = 20.0 * np.log10(np.maximum(rms.astype(np.float64), _MIN_LINEAR))
    effective_ref: float | None = None
    if stored_rms_energy and stored_track_duration:
        full_times = (centers.astype(np.float64) + float(trim_frames)) / float(sample_rate)
        effective_ref = _calibrate_incoming_stored_level(
            stored_rms_energy, stored_track_duration, rms_db, full_times
        )
    if effective_ref is None:
        # Cap reference above the incoming prefix's own 65th percentile so loud intros never tuck.
        effective_ref = max(reference_db, float(np.percentile(rms_db, TRACK_METER_PERCENTILE)))

    audible_thresh = effective_ref - QUIET_OPENING_DROP_DB
    if ceiling_db is not None and math.isfinite(ceiling_db):
        audible_thresh = min(audible_thresh, ceiling_db)

    above = np.flatnonzero(rms_db >= audible_thresh)
    if above.size == 0:
        opening_sec = trimmed.shape[0] / float(sample_rate)
        if stored_rms_energy and stored_track_duration and ceiling_db is None:
            stored_sec = measure_stored_quiet_opening_seconds(
                stored_rms_energy, stored_track_duration, trim_seconds
            )
            opening_sec = max(opening_sec, stored_sec)
    else:
        first_loud_frame = max(0, int(centers[int(above[0])]) - (win_frames // 2))
        opening_sec = first_loud_frame / float(sample_rate)
    return min(max(0.0, opening_sec), MAX_INTRO_TUCK_SEC)


def measure_stored_quiet_opening_seconds(
    stored_rms_energy: list[float],
    track_duration: float,
    trim_seconds: float,
) -> float:
    """
    Estimate how long an incoming track stays > 20 dB below usual from stored RMS bins alone.

    Used as a coarse fallback when buffered incoming PCM has not yet reached the first loud beat.
    """
    import numpy as np  # noqa: PLC0415

    if not stored_rms_energy or track_duration <= 0.0:
        return 0.0
    stored_arr = np.asarray(stored_rms_energy, dtype=np.float64)
    if stored_arr.size < 10 or not np.isfinite(stored_arr).all() or (stored_arr < 0.0).any():
        return 0.0

    stored_db = 20.0 * np.log10(np.maximum(stored_arr, 1e-6))
    audible_stored = stored_db[stored_db >= float(np.max(stored_db)) - 45.0]
    if audible_stored.size == 0:
        return 0.0
    usual = float(np.percentile(audible_stored, TRACK_METER_PERCENTILE))
    above = np.flatnonzero(stored_db >= usual - QUIET_OPENING_DROP_DB)
    if above.size == 0:
        return 0.0
    bin_dur = track_duration / float(stored_db.size)
    # Back off one bin so a coarse bin boundary never overshoots the first loud beat.
    heard_sec = max(0, int(above[0]) - 1) * bin_dur
    return min(max(0.0, heard_sec - max(0.0, trim_seconds)), MAX_INTRO_TUCK_SEC)


def apply_tail_lift_gain(
    samples: npt.NDArray[np.float32],
    tail_lift: TailLift,
    slice_start_frame: int,
    *,
    in_place: bool = False,
) -> npt.NDArray[np.float32]:
    """
    Apply a smooth linear-dB ``TailLift`` ramp to a slice of outgoing tail audio.

    :param samples: Float32 audio slice of shape ``(frames, channels)``.
    :param tail_lift: Planned gain ramp coordinates relative to the start of the tail buffer.
    :param slice_start_frame: Frame index of ``samples[0]`` within the full tail buffer.
    :param in_place: Mutate ``samples`` in place when ``True``.
    """
    import numpy as np  # noqa: PLC0415

    n_frames = int(samples.shape[0])
    if n_frames == 0 or tail_lift.gain_db <= 0.0:
        return samples
    slice_end = slice_start_frame + n_frames
    if slice_end <= tail_lift.start_frame:
        return samples

    out = samples if in_place else samples.copy()
    frame_idx = np.arange(slice_start_frame, slice_end, dtype=np.float64)
    ramp_len = max(1, tail_lift.end_frame - tail_lift.start_frame)
    progress = np.clip((frame_idx - tail_lift.start_frame) / float(ramp_len), 0.0, 1.0)
    gain = np.power(10.0, (tail_lift.gain_db * progress) / 20.0).astype(np.float32)
    out *= gain[:, np.newaxis]
    return out


def plan_transition(  # noqa: PLR0913
    tail_samples: npt.NDArray[np.float32],
    sample_rate: int,
    cfg: LevelCrossfadeConfig,
    *,
    max_fade_in_frames: int,
    fadein_trim_seconds: float = 0.0,
    in_peak_db: float = 0.0,
    out_track_duration_sec: float | None = None,
    in_track_duration_sec: float | None = None,
    track_usual_db: float | None = None,
    stored_rms_energy: list[float] | None = None,
    stored_track_duration: float | None = None,
    vocal_probabilities: tuple[list[float], float] | None = None,
    in_quiet_opening_seconds: float = 0.0,
    in_fadeout_quiet_opening_seconds: float | None = None,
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
    :param track_usual_db: Whole-track usual RMS loudness in dBFS from ``TrackLevelMeter``.
    :param stored_rms_energy: Optional stored whole-track RMS bins from audio analysis.
    :param stored_track_duration: Duration in seconds matching ``stored_rms_energy`` and
        ``vocal_probabilities``.
    :param vocal_probabilities: Optional ``(probabilities, frame_duration_sec)`` tuple from
        Smart Fades vocal analysis for opportunistic phrase protection.
    :param in_quiet_opening_seconds: Duration in seconds that the incoming track remains
        near-silent after leading silence trim (tucked under cold endings when > 0).
    """
    import numpy as np  # noqa: PLC0415

    total_out = tail_samples.shape[0]
    usable_out = detect_trailing_silence_cut(tail_samples, sample_rate)
    trailing_silence = total_out - usable_out
    fadein_trim_frames = min(
        max(0, round(fadein_trim_seconds * sample_rate)),
        max(0, max_fade_in_frames),
    )

    short_track = _is_short_track(cfg, out_track_duration_sec, in_track_duration_sec)
    if usable_out == 0 or not cfg.auto_mix or short_track or cfg.max_overlap_sec <= 0.0:
        return _zero_overlap_plan(
            sample_rate=sample_rate,
            total_out=total_out,
            usable_out=usable_out,
            trailing_silence=trailing_silence,
            fadein_trim_frames=fadein_trim_frames,
            trigger_db=cfg.trigger_db,
            in_peak_db=in_peak_db,
            short_track_bypass=short_track,
        )

    # Measure the outgoing tail's loudness envelope with a sliding RMS window (200 ms wide,
    # advancing every 10 ms) to smooth out individual waveform cycles.
    win_frames = max(1, round(sample_rate * (ENVELOPE_WINDOW_MS / 1000.0)))
    hop_frames = max(1, round(sample_rate * (ENVELOPE_HOP_MS / 1000.0)))
    rms, centers = _windowed_rms(tail_samples[:usable_out], win_frames, hop_frames)
    if rms.size == 0:
        return _zero_overlap_plan(
            sample_rate=sample_rate,
            total_out=total_out,
            usable_out=usable_out,
            trailing_silence=trailing_silence,
            fadein_trim_frames=fadein_trim_frames,
            trigger_db=cfg.trigger_db,
            in_peak_db=in_peak_db,
        )

    rms_db = 20.0 * np.log10(np.maximum(rms.astype(np.float64), _MIN_LINEAR))
    times = centers.astype(np.float64) / float(sample_rate)
    tail_duration = total_out / float(sample_rate)

    # Upgrade 1: Prefer a whole-track loudness reference (calibrated stored analysis or
    # live TrackLevelMeter) when it is louder than the 20 s tail, so long 30-45 s fade-outs
    # still measure their drop against the real body of the song.
    tail_only_ref_db = _compute_tail_reference_db(rms)
    whole_track_db: float | None = None
    if stored_rms_energy and stored_track_duration:
        whole_track_db = calibrate_stored_usual_level(
            stored_rms_energy, stored_track_duration, rms_db, times, tail_duration
        )
    if whole_track_db is None and track_usual_db is not None and math.isfinite(track_usual_db):
        whole_track_db = track_usual_db
    tail_ref_db = (
        max(tail_only_ref_db, whole_track_db) if whole_track_db is not None else tail_only_ref_db
    )

    effective_floor_db = max(-64.0, min(TRIM_FALL_DB, tail_ref_db + TRIM_FALL_DB))
    effective_trigger_db = max(effective_floor_db, tail_ref_db + cfg.trigger_db)

    # Base level cue: the last moment the outgoing track stays louder than the trigger.
    cue_frame = _find_level_cue_frame(
        rms, centers, win_frames, usable_out, db_to_linear(effective_trigger_db)
    )

    avail_in = max(0, max_fade_in_frames - fadein_trim_frames)
    min_ov = round(cfg.min_overlap_sec * sample_rate)
    max_ov = round(cfg.max_overlap_sec * sample_rate)
    tail_lift: TailLift | None = None

    # Upgrade 4a: Detect a lone closing hit (such as a final gong) in a quiet tail, protect
    # its ring-out window, and optionally lift the quiet lead-in without clipping peaks.
    closing_hit = _detect_closing_hit(
        tail_samples[:usable_out], sample_rate, tail_ref_db, usable_out
    )
    if closing_hit is not None:
        cue_frame, hit_fade_frames, tail_lift = closing_hit
        overlap_frames = max(0, min(hit_fade_frames, max_ov, usable_out - cue_frame, avail_in))
        return LevelTransitionPlan(
            sample_rate=sample_rate,
            total_out_frames=total_out,
            pre_frames=usable_out - overlap_frames,
            overlap_frames=overlap_frames,
            usable_out_frames=usable_out,
            trailing_silence_frames=trailing_silence,
            fadein_trim_frames=fadein_trim_frames,
            tail_ref_db=tail_ref_db,
            effective_trigger_db=effective_trigger_db,
            in_peak_db=in_peak_db,
            short_track_bypass=False,
            fadeout_delay_frames=0,
            tail_lift=tail_lift,
        )

    # Upgrade 4b: If the final seconds are a clean decaying chord with no new note attacks,
    # nudge the cue slightly earlier so long sustained rings do not drag.
    cue_frame = _apply_ringing_chord_lead(
        rms_db, times, sample_rate, tail_ref_db, cue_frame, usable_out
    )

    # Upgrade 4c: On an abrupt cold ending, wait up to 0.5 s for a brief snare/reverb echo
    # to decay below -20 dB so the incoming attack does not clip the reverb snap.
    cue_frame = _apply_cold_stop_echo_guard(
        rms_db, times, sample_rate, tail_ref_db, cue_frame, usable_out
    )

    # Pure-NumPy phrase resurgence hysteresis: on deep fade-outs (radio/gentle presets),
    # hold past a final word or melodic phrase that rises back just under the trigger.
    if cfg.trigger_db <= _PHRASE_GUARD_MAX_TRIGGER_DB:
        cue_frame = _apply_phrase_resurgence_guard(
            rms_db, times, sample_rate, effective_trigger_db, cue_frame, usable_out
        )

    drop_sec = _last_time_above(rms_db, times, tail_ref_db - _ENDING_DROP_DB)

    # Upgrade 2: Opportunistic vocal-phrase guard (both abrupt stops and audible fade-outs)
    # when Smart Fades vocal probabilities are already stored for the outgoing track.
    # When no vocal analysis is stored and the track stops abruptly, fall back to a light
    # spectral voice check (500 ms FFT) so an unaccompanied closing word is not cut off.
    if vocal_probabilities is not None and stored_track_duration:
        cue_frame = _apply_vocal_phrase_guard(
            vocal_probabilities=vocal_probabilities,
            track_duration=stored_track_duration,
            tail_duration=tail_duration,
            rms_db=rms_db,
            times=times,
            tail_ref_db=tail_ref_db,
            cue_frame=cue_frame,
            usable_out=usable_out,
            sample_rate=sample_rate,
        )
    elif ((cue_frame / float(sample_rate)) - drop_sec) <= _COLD_ENDING_WINDOW_SEC:
        cue_frame = _apply_spectral_voice_guard(
            tail_samples=tail_samples[:usable_out],
            rms_db=rms_db,
            times=times,
            sample_rate=sample_rate,
            effective_trigger_db=effective_trigger_db,
            cue_frame=cue_frame,
            usable_out=usable_out,
        )

    raw_overlap = max(0, usable_out - cue_frame)
    overlap_frames = max(0, min(max(min_ov, raw_overlap), max_ov, usable_out, avail_in))
    pre_frames = usable_out - overlap_frames

    # Upgrade 3: When Track A stops cold or has a genuine recorded fade-out (not a false
    # ending or quiet coda) and Track B opens near-silent in radio/asymmetric mode (0%
    # fade-in), tuck Track B's quiet opening underneath Track A's ending (`fadeout_delay_frames`)
    # so there is no dead gap.
    fadeout_delay_frames = _compute_intro_tuck_frames(
        rms_db=rms_db,
        times=times,
        sample_rate=sample_rate,
        tail_ref_db=tail_ref_db,
        drop_sec=drop_sec,
        cue_frame=cue_frame,
        pre_frames=pre_frames,
        overlap_frames=overlap_frames,
        avail_in=avail_in,
        max_ov=max_ov,
        cfg=cfg,
        in_quiet_opening_seconds=in_quiet_opening_seconds,
        in_fadeout_quiet_opening_seconds=in_fadeout_quiet_opening_seconds,
    )
    if fadeout_delay_frames > 0:
        pre_frames -= fadeout_delay_frames
        overlap_frames += fadeout_delay_frames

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
        fadeout_delay_frames=fadeout_delay_frames,
        tail_lift=None,
    )


def build_fade_out_curve(
    num_frames: int,
    cfg: LevelCrossfadeConfig,
) -> npt.NDArray[np.float32]:
    """
    Build the per-frame outgoing gain envelope across the overlap window.

    :param num_frames: Overlap length in PCM frames.
    :param cfg: Level crossfade configuration.
    """
    import numpy as np  # noqa: PLC0415

    if num_frames <= 0:
        return np.empty(0, dtype=np.float32)

    curve_exp = max(1.0, cfg.fade_out_curve)
    ramp = np.linspace(1.0, 0.0, num_frames, dtype=np.float32)
    if curve_exp == 1.0:
        return ramp
    if curve_exp == 2.0:
        ramp *= ramp
        return ramp
    np.power(ramp, np.float32(curve_exp), out=ramp)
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
    fade_frames = round(num_frames * frac)
    if fade_frames <= 1:
        # Default radio/asymmetric behavior: start incoming track immediately at 100%,
        # with only a tiny micro-ramp if leading silence was cut mid-waveform.
        gain = np.ones(num_frames, dtype=np.float32)
        if apply_cut_smoothing:
            smooth_n = min(num_frames, max(1, round(sample_rate * (SMOOTH_MS / 1000.0))))
            gain[:smooth_n] = np.linspace(0.0, 1.0, smooth_n, dtype=np.float32)
        return gain

    ramp = np.linspace(0.0, 1.0, fade_frames, dtype=np.float32)
    if fade_frames < num_frames:
        out = np.empty(num_frames, dtype=np.float32)
        out[:fade_frames] = ramp
        out[fade_frames:] = 1.0
        return out
    return ramp


def soft_limit(
    samples: npt.NDArray[np.float32],
    knee: float = SOFT_LIMIT_KNEE,
    ceiling: float = SOFT_LIMIT_CEILING,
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

    # When two loud tracks sum above 0 dBFS during an overlap, a smooth tanh knee above
    # 0.95 prevents harsh digital flat-top clipping while leaving quieter audio untouched.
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


def apply_edge_ramp(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    *,
    fade_in: bool,
) -> npt.NDArray[np.float32]:
    """
    Apply a short linear anti-click ramp to the start or end of a trimmed audio slice.

    :param samples: Audio array of shape ``(frames, channels)``.
    :param sample_rate: Sample rate in Hz.
    :param fade_in: ``True`` ramps the start up (0 -> 1); ``False`` ramps the end down (1 -> 0).
    """
    import numpy as np  # noqa: PLC0415

    n_frames = samples.shape[0]
    if n_frames == 0:
        return samples
    smooth_n = min(n_frames, max(1, round(sample_rate * (SMOOTH_MS / 1000.0))))
    out = samples.copy()
    ramp = np.linspace(0.0 if fade_in else 1.0, 1.0 if fade_in else 0.0, smooth_n, dtype=np.float32)
    if fade_in:
        out[:smooth_n] *= ramp[:, np.newaxis]
    else:
        out[-smooth_n:] *= ramp[:, np.newaxis]
    return out


def _decode_s24le(buf: memoryview, channels: int) -> npt.NDArray[np.float32]:
    """Unpack little-endian 24-bit signed PCM bytes into float32 samples."""
    import numpy as np  # noqa: PLC0415

    # NumPy has no native 3-byte int24 type. Placing the 3 bytes into the upper 3 bytes of
    # a zero-initialized int32 makes bit 31 the sign bit automatically; scaling by
    # 2^-31 (= 1 / (256 * 2^23)) yields exact signed float32 samples.
    n_samples = len(buf) // 3
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_samples, 3)
    padded = np.zeros((n_samples, 4), dtype=np.uint8)
    padded[:, 1:] = raw
    out = padded.view("<i4").ravel().astype(np.float32)
    out *= np.float32(1.0 / (256.0 * _SCALE_S24))
    return out.reshape(-1, channels)


def _encode_s24le(clipped: npt.NDArray[np.float32]) -> bytes:
    """Pack clipped float32 samples into 3-byte little-endian signed 24-bit PCM."""
    import numpy as np  # noqa: PLC0415

    scaled = np.multiply(clipped, _SCALE_S24 - 1.0, dtype=np.float64)
    np.rint(scaled, out=scaled)
    np.clip(scaled, -0x800000, 0x7FFFFF, out=scaled)
    return scaled.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


def _resolve_silence_threshold(
    threshold_db: float,
    *,
    peak_amp: float,
    floor_db: float,
) -> float:
    """Translate a peak-relative silence threshold into linear amplitude."""
    abs_thresh = db_to_linear(threshold_db)
    if peak_amp > _MIN_LINEAR:
        return max(db_to_linear(floor_db), min(abs_thresh, peak_amp * abs_thresh))
    return abs_thresh


def _is_short_track(
    cfg: LevelCrossfadeConfig,
    out_dur: float | None,
    in_dur: float | None,
) -> bool:
    """Return True when either track is shorter than the configured minimum duration."""
    if cfg.min_track_duration_sec <= 0.0:
        return False
    return (out_dur is not None and out_dur < cfg.min_track_duration_sec) or (
        in_dur is not None and in_dur < cfg.min_track_duration_sec
    )


def _zero_overlap_plan(
    *,
    sample_rate: int,
    total_out: int,
    usable_out: int,
    trailing_silence: int,
    fadein_trim_frames: int,
    trigger_db: float,
    in_peak_db: float,
    short_track_bypass: bool = False,
) -> LevelTransitionPlan:
    """Construct a gap-trimmed plan with zero overlap."""
    return LevelTransitionPlan(
        sample_rate=sample_rate,
        total_out_frames=total_out,
        pre_frames=usable_out,
        overlap_frames=0,
        usable_out_frames=usable_out,
        trailing_silence_frames=trailing_silence,
        fadein_trim_frames=fadein_trim_frames,
        tail_ref_db=-120.0,
        effective_trigger_db=trigger_db,
        in_peak_db=in_peak_db,
        short_track_bypass=short_track_bypass,
    )


def _compute_tail_reference_db(rms: npt.NDArray[np.float32]) -> float:
    """Estimate the representative loudness of the outgoing tail in dBFS."""
    import numpy as np  # noqa: PLC0415

    # Using the 95th percentile of audible RMS windows (rather than the single loudest
    # sample) ignores isolated drum spikes while accurately reflecting the song's body.
    noise_floor = db_to_linear(TRIM_FALL_DB)
    audible_rms = rms[rms >= noise_floor]
    if audible_rms.size == 0:
        tail_ref_lin = float(np.max(rms))
    else:
        tail_ref_lin = float(np.percentile(audible_rms, TAIL_REFERENCE_PERCENTILE))
    return linear_to_db(tail_ref_lin)


def _find_level_cue_frame(
    rms: npt.NDArray[np.float32],
    centers: npt.NDArray[np.int64],
    win_frames: int,
    usable_out: int,
    trigger_lin: float,
) -> int:
    """Return the outgoing frame where audio last stays at or above ``trigger_lin``."""
    import numpy as np  # noqa: PLC0415

    # Scanning backward from the trimmed end guarantees that a dramatic quiet pause
    # followed by a loud final chord is NOT mistaken for the end of the song.
    above = np.flatnonzero(rms >= trigger_lin)
    if above.size == 0:
        return 0
    last_idx = int(above[-1])
    return min(usable_out, int(centers[last_idx]) + (win_frames // 2))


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
    return np.asarray(np.max(np.abs(samples), axis=1), dtype=np.float32)


def _windowed_rms(
    samples: npt.NDArray[np.float32],
    window_frames: int,
    hop_frames: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Compute sliding RMS envelope in O(N) time using a single prefix sum of squared energy."""
    import numpy as np  # noqa: PLC0415

    n_frames = int(samples.shape[0])
    if n_frames == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)

    win = max(1, min(window_frames, n_frames))
    hop = max(1, hop_frames)
    sq = (
        np.square(samples).astype(np.float64)
        if samples.ndim == 1
        else np.mean(np.square(samples), axis=1, dtype=np.float64)
    )
    csum = np.empty(n_frames + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    starts = np.arange(0, n_frames - win + 1, hop, dtype=np.int64)
    if starts.size == 0:
        starts = np.array([0], dtype=np.int64)
    mean_sq = np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win))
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

    # Group into ~10 ms blocks (min_frames // 25 for 250 ms) and look for a contiguous
    # run of loud blocks. A single 50 ms click resets `run` back to 0, while a real
    # quiet guitar/piano intro sustains above -50 dBFS and triggers the guard.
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


def _measure_block_levels_db(
    raw_bytes: bytes,
    fmt_token: str,
    channels: int,
    block_frames: int,
) -> list[float]:
    """Decode complete 100 ms blocks and return per-block RMS levels in dBFS."""
    import numpy as np  # noqa: PLC0415

    samples = decode_pcm(raw_bytes, fmt_token, channels, copy=False)
    n_blocks = int(samples.shape[0]) // block_frames
    if n_blocks == 0:
        return []
    blocks = samples[: n_blocks * block_frames].reshape(n_blocks, block_frames * channels)
    power = np.mean(np.square(blocks, dtype=np.float64), axis=1)
    levels = 10.0 * np.log10(np.maximum(power, _MIN_LINEAR))
    return [float(val) for val in levels.tolist()]


def _last_time_above(
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    threshold_db: float,
) -> float:
    """Return the last timestamp where ``rms_db`` exceeds ``threshold_db``, or ``0.0``."""
    import numpy as np  # noqa: PLC0415

    above = np.flatnonzero(rms_db > threshold_db)
    return float(times[int(above[-1])]) if above.size else 0.0


def _detect_closing_hit(
    usable_tail: npt.NDArray[np.float32],
    sample_rate: int,
    ref_db: float,
    usable_out: int,
) -> tuple[int, int, TailLift | None] | None:
    """
    Detect an isolated late hit (such as a closing gong) in an otherwise quiet ending.

    Returns ``(cue_frame, fade_frames, tail_lift)`` when found, or ``None``.
    """
    import numpy as np  # noqa: PLC0415

    win = max(1, round(sample_rate * 0.050))
    hop = max(1, round(sample_rate * (ENVELOPE_HOP_MS / 1000.0)))
    rms, centers = _windowed_rms(usable_tail, win, hop)
    if rms.size < 140:
        return None

    times = centers.astype(np.float64) / float(sample_rate)
    rel_db = 20.0 * np.log10(np.maximum(rms.astype(np.float64), _MIN_LINEAR)) - ref_db
    usable_sec = usable_out / float(sample_rate)

    drop_sec = _last_time_above(rel_db, times, -9.0)
    earliest = drop_sec + 1.0
    latest = usable_sec - 1.0
    if earliest >= latest:
        return None

    # Find sharp onset steps (> 3 dB over 50 ms) that rise >= 15 dB over the preceding
    # quiet floor and still ring above -30 dB relative to song body 0.3-0.8 s later.
    steps = rel_db[5:] - rel_db[:-5]
    candidates: list[tuple[float, float, float]] = []
    for idx in np.flatnonzero(steps > 3.0):
        i = int(idx)
        if i < 50 or i + 80 >= rel_db.size:
            continue
        if not (earliest <= times[i] <= latest):
            continue
        nearby = steps[max(0, i - 20) : min(steps.size, i + 21)]
        if steps[i] < float(nearby.max()):
            continue
        peak_i = i + int(np.argmax(rel_db[i : min(rel_db.size, i + 35)]))
        if peak_i + 80 > rel_db.size:
            continue
        rise = float(rel_db[peak_i] - np.median(rel_db[i - 50 : i - 8]))
        rings = float(np.median(rel_db[peak_i + 30 : peak_i + 80])) > _HIT_FLOOR_REL_DB
        candidates.append((float(times[i]), float(rel_db[peak_i]), rise if rings else 0.0))

    big = [hit for hit in candidates if hit[2] >= _HIT_RISE_DB]
    if not big:
        return None
    when, level_rel, _ = big[-1]
    # Reject if music resumes after the hit or if this is part of a repeating drum pattern.
    if any(t > when + 0.4 and lvl > level_rel - 6.0 for t, lvl, _ in candidates):
        return None
    if any(t < when - 0.4 and lvl > level_rel - 6.0 for t, lvl, _ in big):
        return None

    rung_out = _last_time_above(rel_db, times, level_rel - 9.0)
    cue_sec = min(max(rung_out, when + _HIT_RING_MIN_SEC), when + _HIT_RING_MAX_SEC, usable_sec)
    fade_sec = min(max(usable_sec - cue_sec, 0.05), _HIT_MAX_FADE_SEC)

    drop_frame = min(usable_out, max(0, round(drop_sec * sample_rate)))
    tail_after_drop = usable_tail[drop_frame:]
    peak_after_drop = _array_peak(tail_after_drop)
    lift: TailLift | None = None
    if peak_after_drop > _MIN_LINEAR:
        gain_db = min(
            _HIT_MAX_LIFT_DB,
            -level_rel - 6.0,
            max(0.0, when - drop_sec) * _HIT_LIFT_DB_PER_SEC,
            _HIT_PEAK_CEILING_DB - linear_to_db(peak_after_drop),
        )
        end_frame = min(usable_out, max(drop_frame, round((when - 0.3) * sample_rate)))
        if gain_db >= _HIT_MIN_LIFT_DB and end_frame > drop_frame:
            lift = TailLift(start_frame=drop_frame, end_frame=end_frame, gain_db=float(gain_db))

    cue_frame = min(usable_out, max(0, round(cue_sec * sample_rate)))
    fade_frames = max(0, round(fade_sec * sample_rate))
    return cue_frame, fade_frames, lift


def _apply_ringing_chord_lead(
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    sample_rate: int,
    ref_db: float,
    cue_frame: int,
    usable_out: int,
) -> int:
    """Move ``cue_frame`` slightly earlier when the final seconds are a clean decaying chord."""
    import numpy as np  # noqa: PLC0415

    cue_sec = cue_frame / float(sample_rate)
    ring_start = _last_time_above(rms_db, times, ref_db - _RING_DROP_DB)
    ring_mask = (times > ring_start) & (times <= cue_sec)
    ring_dur = float(ring_mask.sum()) * (ENVELOPE_HOP_MS / 1000.0)
    if not (0.2 <= ring_dur <= _RING_MAX_SEC):
        return cue_frame

    # Smooth power over 100 ms so guitar vibrato or distortion beating is not read as a new note.
    power = np.power(10.0, rms_db / 10.0)
    smoothed_db = 10.0 * np.log10(
        np.maximum(
            np.convolve(power, np.ones(10, dtype=np.float64) / 10.0, mode="same"), _MIN_LINEAR
        )
    )
    indices = np.flatnonzero(ring_mask)
    prev = np.maximum(indices - 10, 0)
    if float((smoothed_db[indices] - smoothed_db[prev]).max()) >= _NEW_NOTE_RISE_DB:
        return cue_frame

    new_sec = max(float(times[int(indices[0])]), cue_sec - _RING_LEAD_SEC)
    return min(usable_out, max(0, round(new_sec * sample_rate)))


def _apply_cold_stop_echo_guard(
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    sample_rate: int,
    ref_db: float,
    cue_frame: int,
    usable_out: int,
) -> int:
    """Wait up to 0.5 s for a short reverb/cymbal echo to decay on an abrupt cold ending."""
    cue_sec = cue_frame / float(sample_rate)
    usable_sec = usable_out / float(sample_rate)
    if usable_sec - cue_sec > _COLD_ENDING_WINDOW_SEC:
        return cue_frame
    faded_sec = _last_time_above(rms_db, times, ref_db - _ECHO_DROP_DB)
    if 0.0 < faded_sec - cue_sec <= _MAX_ECHO_HOLD_SEC:
        return min(usable_out, round(faded_sec * sample_rate))
    return cue_frame


def _apply_phrase_resurgence_guard(
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    sample_rate: int,
    effective_trigger_db: float,
    cue_frame: int,
    usable_out: int,
) -> int:
    """
    Hold ``cue_frame`` past a final syllable or phrase surging right under the trigger level.

    A single hard level threshold can split a fading vocal line if a breath dips below
    ``effective_trigger_db`` and the final word peaks 1-2 dB shy of the threshold. Checking
    the next 2.0 s for a >= 3 dB resurgence that stays within 3 dB of the trigger protects
    quiet closing words without delaying smooth monotonic fade-outs or cold stops.
    """
    import numpy as np  # noqa: PLC0415

    cue_sec = cue_frame / float(sample_rate)
    max_sec = cue_sec + _PHRASE_GUARD_WINDOW_SEC
    idxs = np.flatnonzero((times >= cue_sec) & (times <= max_sec))
    if idxs.size == 0:
        return cue_frame

    floor_db = max(effective_trigger_db - _PHRASE_GUARD_MARGIN_DB, _VOCAL_AUDIBLE_ABS_DB)
    hop_sec = ENVELOPE_HOP_MS / 1000.0
    dip_min_hops = max(1, round(_PHRASE_GUARD_DIP_MIN_SEC / hop_sec))
    dip_max_hops = max(dip_min_hops + 1, round(_PHRASE_GUARD_DIP_MAX_SEC / hop_sec))

    hold_idx: int | None = None
    phrase_peak_db = -120.0
    for raw_idx in idxs:
        idx = int(raw_idx)
        level_db = float(rms_db[idx])
        if level_db < floor_db:
            continue
        lo = max(0, idx - dip_max_hops)
        hi = max(lo + 1, idx - dip_min_hops)
        if level_db - float(np.min(rms_db[lo:hi])) >= _PHRASE_GUARD_RISE_DB:
            hold_idx = idx
            phrase_peak_db = max(phrase_peak_db, level_db)

    if hold_idx is None:
        return cue_frame

    # Release hysteresis: hold past the phrase's natural decay (5 dB below its own peak,
    # floored at audibility) so the final consonant and reverb tail are not clipped.
    release_db = max(phrase_peak_db - _PHRASE_GUARD_RELEASE_DROP_DB, _VOCAL_AUDIBLE_ABS_DB)
    end_idx = hold_idx
    while (
        end_idx + 1 < rms_db.size
        and times[end_idx + 1] <= max_sec
        and rms_db[end_idx + 1] >= release_db
    ):
        end_idx += 1

    new_sec = float(times[end_idx]) + (ENVELOPE_WINDOW_MS / 2000.0)
    return min(usable_out, max(cue_frame, round(new_sec * sample_rate)))


def _apply_vocal_phrase_guard(
    *,
    vocal_probabilities: tuple[list[float], float],
    track_duration: float,
    tail_duration: float,
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    tail_ref_db: float,
    cue_frame: int,
    usable_out: int,
    sample_rate: int,
) -> int:
    """
    Delay ``cue_frame`` up to 2.0 s when Smart Fades vocal data detects singing at the cue.

    Works on both abrupt stops and audible fade-outs, stopping early if the audio drops
    below audibility so dead silence is never held.
    """
    import numpy as np  # noqa: PLC0415

    probs, frame_dur = vocal_probabilities
    if not probs or frame_dur <= 0.0 or track_duration <= 0.0:
        return cue_frame

    cue_sec = cue_frame / float(sample_rate)
    audible_floor = max(tail_ref_db + _VOCAL_AUDIBLE_REL_DB, _VOCAL_AUDIBLE_ABS_DB)

    def _level_at(sec: float) -> float:
        idx = int(np.searchsorted(times, sec))
        idx = min(max(0, idx), rms_db.size - 1)
        return float(rms_db[idx])

    if _level_at(cue_sec) < audible_floor:
        return cue_frame

    tail_start = max(0.0, track_duration - tail_duration)
    first_bin = max(0, int((tail_start + cue_sec) / frame_dur))
    if first_bin >= len(probs) or probs[first_bin] < _VOCAL_PROB_THRESHOLD:
        return cue_frame

    max_sec = min(usable_out / float(sample_rate), cue_sec + _MAX_VOCAL_HOLD_SEC)
    hold_sec = cue_sec
    for bin_idx in range(first_bin, len(probs)):
        local_sec = (bin_idx * frame_dur) - tail_start
        if local_sec >= max_sec:
            hold_sec = max_sec
            break
        if local_sec > cue_sec and _level_at(local_sec) < audible_floor:
            hold_sec = local_sec
            break
        if probs[bin_idx] < _VOCAL_PROB_THRESHOLD:
            hold_sec = max(cue_sec, local_sec)
            break
        hold_sec = max(cue_sec, local_sec)

    return min(usable_out, max(cue_frame, round(hold_sec * sample_rate)))


def _calibrate_incoming_stored_level(
    stored_rms_energy: list[float],
    track_duration: float,
    head_rms_db: npt.NDArray[np.float64],
    head_times: npt.NDArray[np.float64],
) -> float | None:
    """Calibrate an incoming track's stored whole-track RMS level onto its live head PCM scale."""
    import numpy as np  # noqa: PLC0415

    if not stored_rms_energy or track_duration <= 0.0 or head_rms_db.size == 0:
        return None
    stored_arr = np.asarray(stored_rms_energy, dtype=np.float64)
    if stored_arr.size < 10 or not np.isfinite(stored_arr).all() or (stored_arr < 0.0).any():
        return None

    stored_db = 20.0 * np.log10(np.maximum(stored_arr, 1e-6))
    bin_dur = track_duration / float(stored_db.size)
    head_power = np.power(10.0, head_rms_db / 10.0)
    max_time = float(head_times[-1])

    offsets: list[tuple[float, float]] = []
    for idx in range(2, stored_db.size - 1):
        left = idx * bin_dur
        if left > max_time:
            break
        mask = (head_times >= left) & (head_times <= left + bin_dur + 0.05)
        if mask.any():
            live_db = 10.0 * math.log10(max(float(head_power[mask].mean()), _MIN_LINEAR))
            offsets.append((float(stored_db[idx]), live_db - float(stored_db[idx])))
    if len(offsets) < 10:
        return None

    loudest = sorted(offsets)[-max(10, len(offsets) // 3) :]
    median_offset = float(np.median([off for _, off in loudest]))
    audible_stored = stored_db[stored_db >= float(np.max(stored_db)) - 45.0]
    if audible_stored.size == 0:
        return None
    return float(np.percentile(audible_stored, TRACK_METER_PERCENTILE)) + median_offset


def _is_recorded_fade_out(
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    ref_db: float,
    drop_sec: float,
    cue_sec: float,
) -> bool:
    """
    Return whether the tail decays monotonically like a recorded fade-out rather than a coda.

    Checks two properties after the outgoing level first drops below ``ref_db - 9 dB``:
    1. No comeback where the 1 s sliding median rises > 4 dB above its running minimum
       while still above -13 dB relative to the song body (which indicates a false ending
       or quiet-to-loud coda rather than a fade-out).
    2. Across four equal quarters from ``drop_sec`` to ``cue_sec``, loudness falls by at
       least 4 dB overall with no quarter climbing by 1.5 dB or more.
    """
    import numpy as np  # noqa: PLC0415

    hop_sec = ENVELOPE_HOP_MS / 1000.0
    ending = rms_db[times > drop_sec] - ref_db
    second_hops = max(1, round(1.0 / hop_sec))
    if ending.size < second_hops:
        return False

    windows = np.lib.stride_tricks.sliding_window_view(ending, second_hops)[::10]
    if windows.size > 0:
        sec_medians = np.median(windows, axis=1)
        comes_back = sec_medians > (np.minimum.accumulate(sec_medians) + _COMEBACK_RISE_DB)
        if bool((comes_back & (sec_medians > -_COMEBACK_DROP_DB)).any()):
            return False

    span_hops = max(4, round((cue_sec - drop_sec) / hop_sec))
    until_cue = ending[:span_hops]
    if until_cue.size < 4:
        return False
    quarters = [float(np.median(part)) for part in np.array_split(until_cue, 4)]
    if quarters[-1] > quarters[0] - _FADE_OUT_FALL_DB:
        return False
    return all(
        quarters[idx + 1] < quarters[idx] + _FADE_OUT_MAX_RISE_DB
        for idx in range(len(quarters) - 1)
    )


def _sounds_like_voice(
    tail_samples: npt.NDArray[np.float32],
    sample_rate: int,
    cue_frame: int,
    usable_out: int,
) -> bool:
    """
    Return whether the 500 ms after ``cue_frame`` spectrally resembles an unaccompanied voice.

    A ringing full-band chord carries substantial bass energy (20-200 Hz >= -3 dB share),
    whereas a lone spoken or sung closing word has little sub-200 Hz energy alongside
    consonant/breath sibilance in 5-16 kHz (> -27 dB share).
    """
    import numpy as np  # noqa: PLC0415

    if sample_rate <= 0:
        return False
    end_frame = min(usable_out, cue_frame + round(_VOICE_HEARD_SEC * sample_rate))
    seg = tail_samples[cue_frame:end_frame]
    min_frames = round(TRACK_METER_BLOCK_SEC * sample_rate)
    if seg.shape[0] < min_frames:
        return False
    mono = seg if seg.ndim == 1 else np.mean(seg, axis=1, dtype=np.float64)
    windowed = mono * np.hanning(mono.shape[0])
    power = np.square(np.abs(np.fft.rfft(windowed)))
    total_power = float(power.sum())
    if total_power <= _MIN_LINEAR:
        return False
    freqs = np.fft.rfftfreq(mono.shape[0], 1.0 / float(sample_rate))

    def _band_share_db(lo_hz: float, hi_hz: float) -> float:
        band = float(power[(freqs >= lo_hz) & (freqs < hi_hz)].sum())
        return 10.0 * math.log10((band + _MIN_LINEAR) / (total_power + _MIN_LINEAR))

    return (
        _band_share_db(20.0, 200.0) < _VOICE_MAX_BASS_DB
        and _band_share_db(5000.0, 16000.0) > _VOICE_MIN_HIGHS_DB
    )


def _apply_spectral_voice_guard(
    *,
    tail_samples: npt.NDArray[np.float32],
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    sample_rate: int,
    effective_trigger_db: float,
    cue_frame: int,
    usable_out: int,
) -> int:
    """Hold ``cue_frame`` up to 1.0 s on a cold stop if an unaccompanied voice continues."""
    if not _sounds_like_voice(tail_samples, sample_rate, cue_frame, usable_out):
        return cue_frame
    cue_sec = cue_frame / float(sample_rate)
    word_floor_db = max(effective_trigger_db - _SPECTRAL_VOICE_DROP_DB, _VOCAL_AUDIBLE_ABS_DB)
    word_end_sec = _last_time_above(rms_db, times, word_floor_db)
    if word_end_sec <= cue_sec:
        return cue_frame
    held_sec = min(word_end_sec, cue_sec + _MAX_SPECTRAL_VOICE_HOLD_SEC)
    return min(usable_out, max(cue_frame, round(held_sec * sample_rate)))


def _compute_intro_tuck_frames(  # noqa: PLR0913
    *,
    rms_db: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    sample_rate: int,
    tail_ref_db: float,
    drop_sec: float,
    cue_frame: int,
    pre_frames: int,
    overlap_frames: int,
    avail_in: int,
    max_ov: int,
    cfg: LevelCrossfadeConfig,
    in_quiet_opening_seconds: float,
    in_fadeout_quiet_opening_seconds: float | None,
) -> int:
    """Compute how many frames of a quiet incoming intro to tuck under the outgoing ending."""
    if cfg.fade_in_time_pct > 0.0 or avail_in <= overlap_frames:
        return 0
    cue_sec = cue_frame / float(sample_rate)
    is_cold_ending = (cue_sec - drop_sec) <= _COLD_ENDING_WINDOW_SEC or (
        overlap_frames / float(sample_rate)
    ) <= _COLD_ENDING_WINDOW_SEC
    is_fade_out = (not is_cold_ending) and _is_recorded_fade_out(
        rms_db, times, tail_ref_db, drop_sec, cue_sec
    )
    if is_cold_ending:
        tuck_sec = in_quiet_opening_seconds
    elif is_fade_out:
        base_fadeout_tuck = (
            in_fadeout_quiet_opening_seconds
            if in_fadeout_quiet_opening_seconds is not None
            else in_quiet_opening_seconds
        )
        tuck_sec = max(0.0, base_fadeout_tuck - _INTRO_TUCK_FADEOUT_MARGIN_SEC)
    else:
        return 0

    if tuck_sec <= 0.05:
        return 0
    return max(
        0,
        min(
            round(min(tuck_sec, MAX_INTRO_TUCK_SEC) * sample_rate),
            pre_frames,
            max(0, avail_in - overlap_frames),
            max(0, max_ov - overlap_frames),
        ),
    )
