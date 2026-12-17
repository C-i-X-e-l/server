"""Tests for the pure-NumPy level-triggered asymmetric crossfade engine and mixer integration."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from music_assistant_models.enums import ContentType, CrossfadeMode, MediaType
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.constants import CONF_PLAYER_QUEUES
from music_assistant.controllers.streams.constants import (
    CONF_LEVEL_CROSSFADE_LOOKAHEAD,
    CONF_LEVEL_CROSSFADE_MAX_OVERLAP,
    CONF_LEVEL_CROSSFADE_PRESET,
    CONF_LEVEL_CROSSFADE_TRIGGER_DB,
    LEVEL_CROSSFADE_PRESET_CUSTOM,
)
from music_assistant.controllers.streams.smart_fades.fades import StandardCrossFade
from music_assistant.controllers.streams.smart_fades.level_crossfade import (
    LevelCrossFade,
    LevelCrossfadeConfig,
    analyze_incoming_head,
    build_fade_in_curve,
    build_fade_out_curve,
    build_level_crossfade,
    db_to_linear,
    decode_pcm,
    detect_trailing_silence_cut,
    encode_pcm,
    level_crossfade_config_from_mass,
    plan_transition,
    soft_limit,
    sync_level_crossfade_config,
)
from music_assistant.controllers.streams.smart_fades.mixer import SmartFadesMixer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    import numpy.typing as npt

SR = 44100


def _sine(
    duration_sec: float,
    freq: float = 440.0,
    amp: float = 0.5,
    sr: int = SR,
    channels: int = 2,
) -> npt.NDArray[np.float32]:
    t = np.arange(round(duration_sec * sr), dtype=np.float32) / sr
    wave = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    return np.tile(wave[:, np.newaxis], (1, channels))


def _silence(duration_sec: float, sr: int = SR, channels: int = 2) -> npt.NDArray[np.float32]:
    return np.zeros((round(duration_sec * sr), channels), dtype=np.float32)


def _linear_fadeout(
    duration_sec: float,
    start_amp: float = 0.6,
    end_amp: float = 0.0,
    sr: int = SR,
) -> npt.NDArray[np.float32]:
    n = round(duration_sec * sr)
    tone = _sine(duration_sec, freq=330.0, amp=1.0, sr=sr)
    env = np.linspace(start_amp, end_amp, n, dtype=np.float32)[:, np.newaxis]
    return (tone * env).astype(np.float32)


class _FakeConfigStore:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], Any] = {}
        self.saved = 0

    def get_raw_core_config_value(self, domain: str, key: str, default: Any = None) -> Any:
        return self.values.get((domain, key), default)

    def set_raw_core_config_value(self, domain: str, key: str, value: Any) -> None:
        self.values[(domain, key)] = value

    def save(self, immediate: bool = False) -> None:
        _ = immediate
        self.saved += 1


@pytest.mark.parametrize("fmt", ["f32le", "f64le", "s32le", "s24le", "s16le", "s16be", "u8"])
def test_pcm_roundtrip_all_formats(fmt: str) -> None:
    """Every supported PCM format encodes and decodes back within quantization tolerance."""
    src = _sine(0.05, freq=1000.0, amp=0.75)
    raw = encode_pcm(src, fmt)
    decoded = decode_pcm(raw, fmt, channels=2)
    assert decoded.shape == src.shape
    tol = 0.02 if fmt == "u8" else (2e-4 if fmt.startswith("s16") else 1e-5)
    assert np.max(np.abs(decoded - src)) < tol


def test_trailing_silence_trim_removes_digital_silence() -> None:
    """Trailing digital silence is removed while preserving audible audio."""
    cfg = LevelCrossfadeConfig.from_preset("radio")
    tail = np.concatenate([_sine(4.0, amp=0.4), _silence(6.0)], axis=0)
    cut = detect_trailing_silence_cut(tail, SR, cfg)
    cut_sec = cut / SR
    assert 3.98 <= cut_sec <= 4.05


def test_leading_silence_trim_and_quiet_intro_guard() -> None:
    """Leading dead silence is trimmed while soft sustained intros are preserved."""
    cfg = LevelCrossfadeConfig.from_preset("radio")

    # 1.2s dead silence followed by full-level music -> trims ~1.18s
    head = np.concatenate([_silence(1.2), _sine(3.0, amp=0.5)], axis=0)
    trim_sec, peak_db = analyze_incoming_head(head, SR, cfg)
    assert 1.15 <= trim_sec <= 1.20
    assert peak_db > -10.0

    # Quiet -30 dBFS intro before a full-level hit is music, not silence, and must be kept
    soft_intro = np.concatenate(
        [_silence(0.5), _sine(3.0, amp=db_to_linear(-30.0)), _sine(3.0, amp=db_to_linear(-1.0))],
        axis=0,
    )
    intro_trim, _ = analyze_incoming_head(soft_intro, SR, cfg)
    assert 0.45 <= intro_trim <= 0.50
    partial_trim, _ = analyze_incoming_head(soft_intro[:SR], SR, cfg)
    assert partial_trim == pytest.approx(intro_trim, abs=0.01)

    # A brief 50 ms click before dead silence does not count as an intro
    blip = np.concatenate(
        [_sine(0.05, amp=db_to_linear(-35.0)), _silence(1.0), _sine(3.0, amp=0.5)],
        axis=0,
    )
    blip_trim, _ = analyze_incoming_head(blip, SR, cfg)
    assert 1.00 <= blip_trim <= 1.05


def test_cold_ending_vs_long_fadeout_cueing() -> None:
    """Cold endings keep overlap near zero; long fade-outs overlap smoothly."""
    cfg = LevelCrossfadeConfig.from_preset("radio")

    cold_tail = np.concatenate([_sine(6.0, amp=0.6), _silence(4.0)], axis=0)
    cold_plan = plan_transition(cold_tail, SR, cfg, max_fade_in_frames=SR * 20)
    assert cold_plan.trailing_silence_seconds == pytest.approx(4.0, abs=0.06)
    assert cold_plan.overlap_seconds <= 0.15

    fade_tail = np.concatenate([_sine(3.0, amp=0.7), _linear_fadeout(9.0, 0.7, 0.0)], axis=0)
    fade_plan = plan_transition(fade_tail, SR, cfg, max_fade_in_frames=SR * 20)
    assert 0.35 <= fade_plan.overlap_seconds <= cfg.max_overlap_sec
    assert fade_plan.pre_seconds > 3.0


def test_peak_relative_invariant_across_loudness_levels() -> None:
    """Peak-relative mode cues at the same musical point across a 12 dB level shift."""
    cfg = LevelCrossfadeConfig.from_preset("radio", {"level_reference": "peak_relative"})
    loud_tail = np.concatenate([_sine(3.0, amp=0.8), _linear_fadeout(8.0, 0.8, 0.0)], axis=0)
    quiet_tail = (loud_tail * 0.25).astype(np.float32)

    plan_loud = plan_transition(loud_tail, SR, cfg, max_fade_in_frames=SR * 20)
    plan_quiet = plan_transition(quiet_tail, SR, cfg, max_fade_in_frames=SR * 20)
    assert abs(plan_loud.overlap_seconds - plan_quiet.overlap_seconds) < 0.25


def test_dramatic_pause_before_final_hit_not_falsely_cued() -> None:
    """A quiet pause before a loud final chord must not trigger an early crossfade."""
    cfg = LevelCrossfadeConfig.from_preset("radio")
    tail = np.concatenate(
        [_sine(4.0, amp=0.6), _silence(1.5), _sine(1.5, amp=0.6), _silence(2.0)],
        axis=0,
    )
    plan = plan_transition(tail, SR, cfg, max_fade_in_frames=SR * 20)
    assert plan.pre_seconds >= 6.8
    assert plan.overlap_seconds <= 0.25


def test_asymmetric_curves_and_soft_limit() -> None:
    """Radio preset punches incoming track in at 100% while ramping outgoing down smoothly."""
    cfg = LevelCrossfadeConfig.from_preset("radio")
    n = SR * 4
    g_in = build_fade_in_curve(n, cfg, SR)
    g_out = build_fade_out_curve(n, cfg, SR)
    assert np.allclose(g_in, 1.0)
    assert g_out[0] == pytest.approx(1.0)
    assert g_out[-1] == pytest.approx(0.0)
    assert g_out[n // 2] == pytest.approx(0.5**1.7, abs=1e-3)

    quiet = np.array([[0.3, -0.5], [0.8, -0.94]], dtype=np.float32)
    assert np.array_equal(soft_limit(quiet), quiet)
    hot = np.array([[1.4, -1.8], [2.5, -0.5]], dtype=np.float32)
    limited = soft_limit(hot)
    assert float(np.max(np.abs(limited))) <= float(np.float32(0.999))


def test_short_track_guard_bypasses_overlap() -> None:
    """Tracks shorter than min_track_duration_sec skip overlap cleanly."""
    cfg = LevelCrossfadeConfig.from_preset("auto", {"min_track_duration_sec": 30.0})
    tail = np.concatenate([_sine(3.0, amp=0.7), _linear_fadeout(7.0, 0.7, 0.0)], axis=0)
    plan = plan_transition(tail, SR, cfg, max_fade_in_frames=SR * 20, out_track_duration_sec=18.0)
    assert plan.short_track_bypass is True
    assert plan.overlap_frames == 0


async def test_level_crossfade_streaming_apply_and_timing() -> None:
    """LevelCrossFade streams PRE, overlap, and POST cleanly with accurate timing_info."""
    pcm_fmt = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=SR, bit_depth=32, channels=2
    )
    # Exponential fadeout from 0 dB to -48 dB over 7 s gives a realistic ~3 s overlap at -26 dB.
    t_fade = np.arange(int(7.0 * SR), dtype=np.float32) / SR
    fade_env = np.power(10.0, (-48.0 * (t_fade / 7.0)) / 20.0).astype(np.float32)[:, None]
    tail_arr = np.concatenate([_sine(3.0, amp=0.6), _sine(7.0, amp=0.6) * fade_env], axis=0)
    in_arr = np.concatenate([_silence(1.0), _sine(9.0, freq=660.0, amp=0.5)], axis=0)
    tail_bytes = encode_pcm(tail_arr, "f32le")
    in_bytes = encode_pcm(in_arr, "f32le")

    sec_bytes = pcm_fmt.pcm_sample_size

    class _FakeBuf:
        pcm_format = pcm_fmt
        seconds_available = 10

        async def read_chunk_for_analysis(self, idx: int) -> bytes:
            return in_bytes[idx * sec_bytes : (idx + 1) * sec_bytes]

    sd_out = StreamDetails(
        provider="local",
        item_id="a",
        audio_format=pcm_fmt,
        media_type=MediaType.TRACK,
        duration=180,
    )
    sd_in = StreamDetails(
        provider="local",
        item_id="b",
        audio_format=pcm_fmt,
        media_type=MediaType.TRACK,
        duration=200,
    )
    sd_in.buffer = _FakeBuf()

    fade = await build_level_crossfade(
        logger=logging.getLogger("test"),
        fade_in_streamdetails=sd_in,
        fade_out_streamdetails=sd_out,
        fade_out_data=tail_bytes,
        fade_in_bytes_len=len(in_bytes),
        pcm_format=pcm_fmt,
        config=LevelCrossfadeConfig.from_preset("radio"),
    )
    assert isinstance(fade, LevelCrossFade)
    assert fade.timing_info.fadein_trimmed_duration == pytest.approx(0.98, abs=0.05)
    assert fade.timing_info.crossfade_duration > 0.3

    async def _gen() -> AsyncGenerator[bytes]:
        step = 16384
        for off in range(0, len(in_bytes), step):
            yield in_bytes[off : off + step]

    chunks = [chunk async for chunk in fade.apply(tail_bytes, _gen(), pcm_fmt)]
    rendered = decode_pcm(b"".join(chunks), "f32le", channels=2)
    expected_frames = (
        fade.plan.pre_frames
        + fade.plan.overlap_frames
        + (in_arr.shape[0] - fade.plan.fadein_trim_frames - fade.plan.overlap_frames)
    )
    assert abs(rendered.shape[0] - expected_frames) <= 2
    assert float(np.max(np.abs(rendered))) <= 1.0


async def test_mixer_dispatches_level_crossfade_and_falls_back_on_error() -> None:
    """SmartFadesMixer builds LevelCrossFade for LEVEL_CROSSFADE and degrades cleanly on error."""
    pcm_fmt = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=SR, bit_depth=32, channels=2
    )
    mass = MagicMock()
    mass.config = _FakeConfigStore()
    streams = MagicMock()
    streams.mass = mass
    streams.logger = logging.getLogger("test.streams")
    mixer = SmartFadesMixer(streams)

    sd_out = StreamDetails(
        provider="local",
        item_id="a",
        audio_format=pcm_fmt,
        media_type=MediaType.TRACK,
        duration=180,
    )
    sd_in = StreamDetails(
        provider="local",
        item_id="b",
        audio_format=pcm_fmt,
        media_type=MediaType.TRACK,
        duration=200,
    )
    tail_bytes = encode_pcm(_sine(5.0, amp=0.5), "f32le")

    built = await mixer.build(
        fade_in_streamdetails=sd_in,
        fade_out_streamdetails=sd_out,
        pcm_format=pcm_fmt,
        standard_crossfade_duration=8,
        mode=CrossfadeMode.LEVEL_CROSSFADE,
        fade_out_data=tail_bytes,
        fade_in_bytes_len=len(tail_bytes),
    )
    assert isinstance(built, LevelCrossFade)

    # Unsupported PCM format forces build_level_crossfade to return None -> degrades to Standard
    bad_fmt = AudioFormat(content_type=ContentType.FLAC, sample_rate=SR, bit_depth=16, channels=2)
    fallback = await build_level_crossfade(
        logger=logging.getLogger("test"),
        fade_in_streamdetails=sd_in,
        fade_out_streamdetails=sd_out,
        fade_out_data=tail_bytes,
        fade_in_bytes_len=len(tail_bytes),
        pcm_format=bad_fmt,
        config=LevelCrossfadeConfig.from_preset("radio"),
    )
    assert fallback is None
    assert not issubclass(LevelCrossFade, StandardCrossFade)


def test_sync_level_crossfade_config_presets_and_custom() -> None:
    """Selecting a preset updates sliders; editing a slider switches the preset to custom."""
    mass = MagicMock()
    mass.config = _FakeConfigStore()
    mass.config.set_raw_core_config_value(CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_PRESET, "club")

    applied = sync_level_crossfade_config(
        cast("Any", mass), {f"values/{CONF_LEVEL_CROSSFADE_PRESET}"}
    )
    assert applied == "club"
    assert (
        mass.config.get_raw_core_config_value(CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_LOOKAHEAD)
        == 16
    )
    assert (
        mass.config.get_raw_core_config_value(CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_TRIGGER_DB)
        == -3
    )

    mass.config.set_raw_core_config_value(CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_TRIGGER_DB, -15)
    switched = sync_level_crossfade_config(
        cast("Any", mass), {f"values/{CONF_LEVEL_CROSSFADE_TRIGGER_DB}"}
    )
    assert switched == LEVEL_CROSSFADE_PRESET_CUSTOM
    assert (
        mass.config.get_raw_core_config_value(CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_PRESET)
        == LEVEL_CROSSFADE_PRESET_CUSTOM
    )
    cfg = level_crossfade_config_from_mass(cast("Any", mass))
    assert cfg.preset == LEVEL_CROSSFADE_PRESET_CUSTOM
    assert cfg.trigger_db == pytest.approx(-15.0)
    assert cfg.max_overlap_sec == pytest.approx(12.0)
    assert mass.config.get_raw_core_config_value(
        CONF_PLAYER_QUEUES, CONF_LEVEL_CROSSFADE_MAX_OVERLAP
    ) == pytest.approx(12.0)
