# TRANSMUTATION -- audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Pre-morph source matching helpers.

Intent
------
This module is deliberately isolated from engine.morph.  It is a proposed
offline pre-render stage that can be called before SpectralMorpher.process()
once the UI decides where the control belongs.

The API is slot-letter agnostic: callers pass an ordered pair such as
("b", "d") and a dict of source audio.  No code here assumes A/B.

What it does
------------
The transform has two independent lanes:

* Pitch conform: estimate a monophonic-ish F0 contour with confidence, build a
  target contour ("middle", "first", "second", or a concrete source key), then
  retune each source toward that target where confidence is high.
* Tone conform: split the signal with an IIR filterbank, measure band RMS over
  time, and apply gentle dynamic-EQ gains that move each source toward the
  target band-energy shape.
* Loudness conform: measure a smoothed amplitude envelope with attack/release
  speeds and reshape source dynamics toward the chosen reference.

Both lanes are conservative by default.  Low-confidence pitch regions are left
alone and reported in PreMatchReport.warnings.

Suggested render-path interface
-------------------------------
    from engine.prematch import PreMatchSettings, prematch_pair

    settings = PreMatchSettings(
        enabled=True,
        mode="pitch_tone",
        reference="middle",
        strength=0.45,
    )
    result = prematch_pair({"b": audio_b, "d": audio_d}, ("b", "d"), sr, settings)
    sources_for_morph = {
        key: (audio, sr)
        for key, audio in result.audio.items()
    }

The UI should own dynamic labels/options.  The backend needs only source keys,
audio arrays, and settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt


SourceKey = str


@dataclass(frozen=True)
class PitchTrack:
    """Frame-wise F0 estimate and confidence."""

    times: np.ndarray
    f0_hz: np.ndarray
    confidence: np.ndarray
    voiced: np.ndarray
    voiced_fraction: float


@dataclass(frozen=True)
class ToneProfile:
    """Filterbank RMS profile.  Shape is (n_bands, n_frames)."""

    times: np.ndarray
    band_edges_hz: Tuple[float, ...]
    rms: np.ndarray


@dataclass(frozen=True)
class LoudnessProfile:
    """Sample-rate amplitude envelope used for loudness conform."""

    times: np.ndarray
    rms: np.ndarray


@dataclass
class PreMatchReport:
    """Diagnostics intended for warnings, badges, and render logs."""

    pitch_tracks: Dict[SourceKey, PitchTrack] = field(default_factory=dict)
    tone_profiles: Dict[SourceKey, ToneProfile] = field(default_factory=dict)
    loudness_profiles: Dict[SourceKey, LoudnessProfile] = field(default_factory=dict)
    pitch_applied: Dict[SourceKey, bool] = field(default_factory=dict)
    tone_applied: Dict[SourceKey, bool] = field(default_factory=dict)
    loudness_applied: Dict[SourceKey, bool] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class PreMatchResult:
    """Transformed audio plus analysis metadata."""

    audio: Dict[SourceKey, np.ndarray]
    report: PreMatchReport


@dataclass(frozen=True)
class PreMatchSettings:
    """Settings for an optional pre-morph matching pass.

    mode:
        "off", "analysis", "pitch", "tone", "loudness", combinations like
        "pitch_tone_loudness", or "all".
    reference:
        "middle" pulls both sources toward their geometric midpoint.
        "first" / "second" use pair[0] / pair[1].
        A concrete key ("a", "b", "c", "d") may also be supplied.
    strength:
        Overall 0..1 amount.  Per-lane strengths default to this value.
    """

    enabled: bool = True
    mode: str = "pitch_tone"
    reference: str = "middle"
    strength: float = 0.5
    pitch_strength: Optional[float] = None
    tone_strength: Optional[float] = None
    loudness_strength: Optional[float] = None

    # Analysis controls.
    frame_ms: float = 46.0
    hop_ms: float = 12.0
    f0_min_hz: float = 55.0
    f0_max_hz: float = 1600.0
    min_pitch_confidence: float = 0.56
    min_voiced_fraction: float = 0.18
    time_axis: str = "normalized"  # "normalized" or "seconds"

    # Transform controls.
    pitch_strategy: str = "center"  # "center" for one high-quality shift; "f0" for offline contour transfer.
    max_shift_semitones: float = 12.0
    pitch_smooth_frames: int = 5
    pitch_window_ms: float = 92.0
    pitch_hop_ms: float = 46.0
    pitch_sensitivity: float = 5.0      # 0..10; 10 is deliberate "try anyway" mode.
    pitch_protect_source: bool = True   # If false, high sensitivity may override source-agency guards.
    pitch_track_window_ms: float = 120.0
    pitch_track_hop_ms: float = 5.0
    pitch_curve_smooth_ms: float = 180.0
    pitch_stable_ms: float = 160.0
    pitch_bridge_gap_ms: float = 60.0
    pitch_ramp_ms: float = 50.0
    pitch_max_slew_st_per_sec: float = 24.0
    pitch_harmonics: int = 5
    pitch_render_window_ms: float = 220.0
    pitch_render_hop_ms: float = 55.0
    tone_attack_ms: float = 18.0
    tone_release_ms: float = 120.0
    tone_max_gain_db: float = 8.0
    tone_band_edges_hz: Tuple[float, ...] = (
        70.0, 140.0, 280.0, 560.0, 1120.0, 2240.0, 4480.0, 8960.0
    )
    loudness_attack_ms: float = 10.0
    loudness_release_ms: float = 80.0
    loudness_max_gain_db: float = 10.0


def prematch_pair(
    sources: Mapping[SourceKey, np.ndarray],
    pair: Sequence[SourceKey],
    sr: int,
    settings: Optional[PreMatchSettings] = None,
    cancel=None,
) -> PreMatchResult:
    """Return a pair-aware pre-match render without mutating inputs.

    The function accepts any ordered pair of source keys.  Non-pair sources are
    copied through unchanged so callers may pass the full A/B/C/D source dict.
    """

    cfg = settings or PreMatchSettings()
    report = PreMatchReport()
    out = {
        str(k).lower(): _as_mono_float(v).copy()
        for k, v in sources.items()
        if v is not None
    }
    pair_keys = tuple(str(k).lower() for k in pair if str(k).lower() in out)

    if not cfg.enabled or cfg.mode == "off" or len(pair_keys) < 2:
        if len(pair_keys) < 2:
            report.warnings.append("Pre-match skipped: fewer than two active pair sources.")
        return PreMatchResult(out, report)

    mode = cfg.mode.lower()
    do_pitch = _mode_has(mode, "pitch")
    do_tone = _mode_has(mode, "tone")
    do_loudness = _mode_has(mode, "loudness")

    if do_pitch:
        for key in pair_keys:
            _check_cancel(cancel)
            tr = analyze_pitch(out[key], sr, cfg)
            report.pitch_tracks[key] = tr
            if tr.voiced_fraction < cfg.min_voiced_fraction:
                report.warnings.append(
                    f"Pitch Match: source {key.upper()} has a clear fundamental "
                    f"in only {tr.voiced_fraction:.0%} of analysed frames."
                )

    if do_tone:
        for key in pair_keys:
            _check_cancel(cancel)
            report.tone_profiles[key] = analyze_tone(out[key], sr, cfg)

    if do_loudness:
        for key in pair_keys:
            _check_cancel(cancel)
            report.loudness_profiles[key] = analyze_loudness(out[key], sr, cfg)

    if mode == "analysis":
        report.notes.append("Pre-match analysis only; audio was not transformed.")
        return PreMatchResult(out, report)

    pitch_amount = _clamp01(cfg.strength if cfg.pitch_strength is None else cfg.pitch_strength)
    tone_amount = _clamp01(cfg.strength if cfg.tone_strength is None else cfg.tone_strength)
    loudness_amount = _clamp01(cfg.strength if cfg.loudness_strength is None else cfg.loudness_strength)

    if do_pitch and pitch_amount > 0.001:
        tracks = report.pitch_tracks
        target_tracks = _build_target_pitch_tracks(pair_keys, tracks, cfg, report)
        for key in pair_keys:
            _check_cancel(cancel)
            tr = tracks[key]
            target = target_tracks.get(key)
            if target is None:
                report.pitch_applied[key] = False
                continue
            if tr.voiced_fraction < cfg.min_voiced_fraction:
                report.pitch_applied[key] = False
                continue
            if _pitch_strategy_is_f0(cfg):
                out[key] = _apply_pitch_f0_conform(out[key], sr, tr, target, cfg, pitch_amount, report, key, cancel)
            elif cfg.pitch_strategy.lower() == "contour":
                out[key] = _apply_pitch_conform(out[key], sr, tr, target, cfg, pitch_amount, report, key, cancel)
            else:
                out[key] = _apply_pitch_center_conform(out[key], sr, tr, target, cfg, pitch_amount, report, key)
            report.pitch_applied[key] = True

    if do_tone and tone_amount > 0.001:
        profiles = report.tone_profiles
        target_profiles = _build_target_tone_profiles(pair_keys, profiles, cfg, report)
        for key in pair_keys:
            _check_cancel(cancel)
            prof = profiles[key]
            target = target_profiles.get(key)
            if target is None:
                report.tone_applied[key] = False
                continue
            out[key] = _apply_tone_conform(out[key], sr, prof, target, cfg, tone_amount)
            report.tone_applied[key] = True

    if do_loudness and loudness_amount > 0.001:
        profiles = report.loudness_profiles
        target_profiles = _build_target_loudness_profiles(pair_keys, profiles, cfg, report)
        for key in pair_keys:
            _check_cancel(cancel)
            prof = profiles[key]
            target = target_profiles.get(key)
            if target is None:
                report.loudness_applied[key] = False
                continue
            out[key] = _apply_loudness_conform(out[key], prof, target, cfg, loudness_amount)
            report.loudness_applied[key] = True

    return PreMatchResult(out, report)


def analyze_pitch(audio: np.ndarray, sr: int, settings: Optional[PreMatchSettings] = None) -> PitchTrack:
    """Estimate an F0 contour using normalised autocorrelation.

    This intentionally avoids FFT-bin pitch tracking.  It is best suited to
    monophonic/harmonic material and returns a confidence curve so bad regions
    can be skipped instead of being forced.
    """

    cfg = settings or PreMatchSettings()
    x = _as_mono_float(audio)
    frame_ms = cfg.pitch_track_window_ms if _pitch_strategy_is_f0(cfg) else cfg.frame_ms
    hop_ms = cfg.pitch_track_hop_ms if _pitch_strategy_is_f0(cfg) else cfg.hop_ms
    frame_n = max(64, int(round(sr * frame_ms * 0.001)))
    hop_n = max(16, int(round(sr * hop_ms * 0.001)))
    if x.size < frame_n:
        x = np.pad(x, (0, frame_n - x.size))

    starts = np.arange(0, max(1, x.size - frame_n + 1), hop_n, dtype=int)
    if starts.size == 0:
        starts = np.array([0], dtype=int)

    f0 = np.zeros(starts.size, dtype=np.float64)
    conf = np.zeros(starts.size, dtype=np.float64)
    win = np.hanning(frame_n).astype(np.float64)
    min_lag = max(1, int(sr / max(cfg.f0_max_hz, 1.0)))
    max_lag = min(frame_n - 2, int(sr / max(cfg.f0_min_hz, 1.0)))
    if max_lag <= min_lag:
        max_lag = min(frame_n - 2, min_lag + 1)

    for i, start in enumerate(starts):
        frame = x[start:start + frame_n]
        if frame.size < frame_n:
            frame = np.pad(frame, (0, frame_n - frame.size))
        windowed = frame * win
        hz, c = _autocorr_f0(windowed, sr, min_lag, max_lag)
        if _pitch_strategy_is_f0(cfg):
            hz, c = _refine_f0_with_harmonics(windowed, sr, hz, c, cfg)
        f0[i] = hz
        conf[i] = c

    voiced = (f0 > 0.0) & (conf >= cfg.min_pitch_confidence)
    f0 = _smooth_f0(f0, voiced, max(1, int(cfg.pitch_smooth_frames)))
    times = (starts + 0.5 * frame_n) / float(sr)
    return PitchTrack(
        times=times,
        f0_hz=f0,
        confidence=conf,
        voiced=voiced,
        voiced_fraction=float(np.mean(voiced)) if voiced.size else 0.0,
    )


def analyze_tone(audio: np.ndarray, sr: int, settings: Optional[PreMatchSettings] = None) -> ToneProfile:
    """Measure filterbank RMS over time using IIR bands, not FFT bins."""

    cfg = settings or PreMatchSettings()
    x = _as_mono_float(audio)
    bands = _filterbank(x, sr, cfg.tone_band_edges_hz)
    hop_n = max(16, int(round(sr * cfg.hop_ms * 0.001)))
    win_n = max(hop_n, int(round(sr * cfg.frame_ms * 0.001)))
    rms = []
    for band in bands:
        rms.append(_frame_rms(band, sr, win_n, hop_n))
    n_frames = max((r.size for r in rms), default=1)
    prof = np.zeros((len(rms), n_frames), dtype=np.float64)
    for i, r in enumerate(rms):
        prof[i] = _resample_curve(r, n_frames)
    times = (np.arange(n_frames) * hop_n + 0.5 * win_n) / float(sr)
    return ToneProfile(times=times, band_edges_hz=tuple(cfg.tone_band_edges_hz), rms=prof)


def analyze_loudness(audio: np.ndarray, sr: int, settings: Optional[PreMatchSettings] = None) -> LoudnessProfile:
    """Measure a full-rate RMS-style envelope for dynamics matching."""

    cfg = settings or PreMatchSettings()
    x = _as_mono_float(audio)
    env = _loudness_envelope(
        x,
        sr,
        attack_ms=cfg.loudness_attack_ms,
        release_ms=cfg.loudness_release_ms,
    )
    times = np.arange(env.size, dtype=np.float64) / float(sr)
    return LoudnessProfile(times=times, rms=env)


def _build_target_pitch_tracks(
    pair_keys: Tuple[SourceKey, ...],
    tracks: Mapping[SourceKey, PitchTrack],
    cfg: PreMatchSettings,
    report: PreMatchReport,
) -> Dict[SourceKey, np.ndarray]:
    ref = cfg.reference.lower()
    first, second = pair_keys[0], pair_keys[1]

    if ref == "first":
        ref_key = first
    elif ref == "second":
        ref_key = second
    elif ref in tracks:
        ref_key = ref
    else:
        ref_key = ""

    targets: Dict[SourceKey, np.ndarray] = {}
    if ref_key:
        ref_track = tracks[ref_key]
        for key in pair_keys:
            targets[key] = _track_on_source_time(ref_track, tracks[key], cfg)
        return targets

    if ref != "middle":
        report.warnings.append(f"Pitch Match: unknown reference '{cfg.reference}', using middle.")

    a, b = tracks[first], tracks[second]
    for key, own, other in ((first, a, b), (second, b, a)):
        other_on_own = _track_on_source_time(other, own, cfg)
        ok = own.voiced & (other_on_own > 0.0)
        target = own.f0_hz.copy()
        # Geometric middle is the perceptually natural midpoint in pitch space.
        target[ok] = np.sqrt(np.maximum(own.f0_hz[ok], 1e-9) * other_on_own[ok])
        targets[key] = target
    return targets


def _build_target_tone_profiles(
    pair_keys: Tuple[SourceKey, ...],
    profiles: Mapping[SourceKey, ToneProfile],
    cfg: PreMatchSettings,
    report: PreMatchReport,
) -> Dict[SourceKey, np.ndarray]:
    ref = cfg.reference.lower()
    first, second = pair_keys[0], pair_keys[1]
    if ref == "first":
        ref_key = first
    elif ref == "second":
        ref_key = second
    elif ref in profiles:
        ref_key = ref
    else:
        ref_key = ""

    targets: Dict[SourceKey, np.ndarray] = {}
    if ref_key:
        ref_prof = profiles[ref_key]
        for key in pair_keys:
            targets[key] = _profile_on_source_time(ref_prof, profiles[key], cfg)
        return targets

    if ref != "middle":
        report.warnings.append(f"Tone Match: unknown reference '{cfg.reference}', using middle.")

    a, b = profiles[first], profiles[second]
    for key, own, other in ((first, a, b), (second, b, a)):
        other_on_own = _profile_on_source_time(other, own, cfg)
        targets[key] = np.sqrt(np.maximum(own.rms, 1e-12) * np.maximum(other_on_own, 1e-12))
    return targets


def _build_target_loudness_profiles(
    pair_keys: Tuple[SourceKey, ...],
    profiles: Mapping[SourceKey, LoudnessProfile],
    cfg: PreMatchSettings,
    report: PreMatchReport,
) -> Dict[SourceKey, np.ndarray]:
    ref = cfg.reference.lower()
    first, second = pair_keys[0], pair_keys[1]
    if ref == "first":
        ref_key = first
    elif ref == "second":
        ref_key = second
    elif ref in profiles:
        ref_key = ref
    else:
        ref_key = ""

    targets: Dict[SourceKey, np.ndarray] = {}
    if ref_key:
        ref_prof = profiles[ref_key]
        for key in pair_keys:
            targets[key] = _loudness_on_source_time(ref_prof, profiles[key], cfg)
        return targets

    if ref != "middle":
        report.warnings.append(f"Loudness Match: unknown reference '{cfg.reference}', using middle.")

    a, b = profiles[first], profiles[second]
    for key, own, other in ((first, a, b), (second, b, a)):
        other_on_own = _loudness_on_source_time(other, own, cfg)
        # Geometric middle keeps loudness ratios symmetric: a quiet source and a
        # loud source both move the same distance in dB toward one another.
        targets[key] = np.sqrt(np.maximum(own.rms, 1e-10) * np.maximum(other_on_own, 1e-10))
    return targets


def _apply_pitch_conform(
    audio: np.ndarray,
    sr: int,
    track: PitchTrack,
    target_f0: np.ndarray,
    cfg: PreMatchSettings,
    amount: float,
    report: PreMatchReport,
    key: SourceKey,
    cancel=None,
) -> np.ndarray:
    x = _as_mono_float(audio)
    if x.size == 0:
        return x.copy()

    ok = track.voiced & (track.f0_hz > 0.0) & (target_f0 > 0.0)
    if not np.any(ok):
        report.warnings.append(f"Pitch Match: source {key.upper()} skipped; no reliable overlap.")
        return x.copy()

    semis = np.zeros_like(track.f0_hz, dtype=np.float64)
    semis[ok] = 12.0 * np.log2(np.maximum(target_f0[ok], 1e-9) / np.maximum(track.f0_hz[ok], 1e-9))
    semis *= amount
    semis = np.clip(semis, -abs(cfg.max_shift_semitones), abs(cfg.max_shift_semitones))
    semis = _smooth_curve(semis, max(1, int(cfg.pitch_smooth_frames)))

    win_n = max(256, int(round(sr * cfg.pitch_window_ms * 0.001)))
    hop_n = max(64, int(round(sr * cfg.pitch_hop_ms * 0.001)))
    win = np.hanning(win_n).astype(np.float64)
    acc = np.zeros(x.size + win_n, dtype=np.float64)
    norm = np.zeros_like(acc)
    starts = np.arange(0, max(1, x.size - 1), hop_n, dtype=int)

    used_fallback = False
    for start in starts:
        _check_cancel(cancel)
        end = start + win_n
        seg = x[start:min(end, x.size)]
        if seg.size < win_n:
            seg = np.pad(seg, (0, win_n - seg.size))
        center_t = (start + 0.5 * win_n) / float(sr)
        shift = float(np.interp(center_t, track.times, semis, left=0.0, right=0.0))
        c = float(np.interp(center_t, track.times, track.confidence, left=0.0, right=0.0))
        if abs(shift) < 0.03 or c < cfg.min_pitch_confidence:
            shifted = seg
        else:
            shifted, fallback = _pitch_shift_segment(seg, sr, shift)
            used_fallback = used_fallback or fallback
        acc[start:end] += shifted[:win_n] * win
        norm[start:end] += win

    out = acc[:x.size]
    n = norm[:x.size]
    mask = n > 1e-8
    out[mask] /= n[mask]
    out[~mask] = x[~mask]
    if used_fallback:
        report.warnings.append(
            "Pitch Match: pyrubberband unavailable or failed; pitch conform was skipped in affected regions."
        )
    return _peak_guard(out, x)


def _apply_pitch_f0_conform(
    audio: np.ndarray,
    sr: int,
    track: PitchTrack,
    target_f0: np.ndarray,
    cfg: PreMatchSettings,
    amount: float,
    report: PreMatchReport,
    key: SourceKey,
    cancel=None,
) -> np.ndarray:
    """Offline F0-contour pitch transfer.

    Unlike the centre lane, this keeps the frame-wise pitch-shift curve.  It is
    intentionally guarded by source-agency and confidence heuristics when
    pitch_protect_source=True, but sensitivity=10 with protection disabled
    collapses those guards toward "try anyway" for creative mangling.
    """
    x = _as_mono_float(audio)
    if x.size == 0:
        return x.copy()

    sens = float(np.clip(cfg.pitch_sensitivity, 0.0, 10.0))
    force = sens / 10.0
    protect = bool(cfg.pitch_protect_source)
    f0_src = np.asarray(track.f0_hz, dtype=np.float64)
    f0_tgt = np.asarray(target_f0, dtype=np.float64)
    if f0_src.size == 0 or f0_tgt.size != f0_src.size:
        report.warnings.append(f"Pitch F0: source {key.upper()} skipped; incompatible pitch tracks.")
        return x.copy()

    # Sensitivity decides how much questionable evidence we admit.  Safe mode
    # still keeps a meaningful confidence floor and shift bounds at sensitivity 10.
    if protect:
        min_conf = 0.78 + (0.42 - 0.78) * force
        min_stable_ms = max(60.0, cfg.pitch_stable_ms * (1.0 - 0.45 * force))
        bridge_gap_ms = cfg.pitch_bridge_gap_ms * (0.6 + 0.8 * force)
        max_shift = abs(cfg.max_shift_semitones)
        max_slew = cfg.pitch_max_slew_st_per_sec * (1.0 + 0.5 * force)
    else:
        min_conf = 0.65 + (0.12 - 0.65) * force
        min_stable_ms = max(30.0, cfg.pitch_stable_ms * (1.0 - 0.80 * force))
        bridge_gap_ms = cfg.pitch_bridge_gap_ms * (0.8 + 2.2 * force)
        max_shift = abs(cfg.max_shift_semitones) * (1.0 + 2.0 * force)
        max_slew = cfg.pitch_max_slew_st_per_sec * (1.0 + 4.0 * force)

    ok = (f0_src > 0.0) & (f0_tgt > 0.0) & (track.confidence >= min_conf)
    dt = _median_dt(track.times)
    gap_frames = max(0, int(round((bridge_gap_ms * 0.001) / dt)))
    stable_frames = max(1, int(round((min_stable_ms * 0.001) / dt)))
    ok = _bridge_false_runs(ok, gap_frames)
    ok = _remove_short_true_runs(ok, stable_frames)
    if not np.any(ok):
        report.warnings.append(
            f"Pitch F0: source {key.upper()} skipped; no stable contour met sensitivity {sens:.1f}."
        )
        return x.copy()

    src_semi = _hz_to_semitones(_interp_invalid_f0(f0_src, ok))
    tgt_semi = _hz_to_semitones(_interp_invalid_f0(f0_tgt, ok))
    raw_shift = np.clip((tgt_semi - src_semi) * amount, -max_shift, max_shift)

    src_slope = _slope_per_second(src_semi, track.times)
    tgt_slope = _slope_per_second(tgt_semi, track.times)
    source_activity = np.maximum(0.0, np.abs(src_slope) - 2.0) / 28.0
    source_agency = np.clip(_smooth_time_curve(source_activity, track.times, 180.0), 0.0, 1.0)
    mobility = 1.0 - source_agency

    same_direction = (src_slope * tgt_slope) > 0.0
    opposite_direction = (src_slope * tgt_slope) < 0.0
    source_flat = np.abs(src_slope) < 2.0
    agreement = np.full(f0_src.size, 0.70 + 0.30 * force, dtype=np.float64)
    agreement[source_flat] = 1.0
    agreement[same_direction] = 1.0
    agreement[opposite_direction] = 0.12 + 0.88 * force

    weight = np.clip(mobility * agreement, 0.0, 1.0)
    if protect:
        # Sensitivity can override musical resistance, but safe mode retains the
        # confidence/stability/shift/slew limits above.
        weight = weight * (1.0 - force) + force
    else:
        # With protection off, high sensitivity is intentionally destructive.
        hard_force = force ** 0.55
        weight = weight * (1.0 - hard_force) + hard_force

    gate = _ramp_mask(ok, max(1, int(round((cfg.pitch_ramp_ms * 0.001) / dt))))
    shift_curve = raw_shift * weight * gate
    shift_curve[~np.isfinite(shift_curve)] = 0.0
    shift_curve = _smooth_time_curve(shift_curve, track.times, cfg.pitch_curve_smooth_ms)
    shift_curve = _limit_slew(shift_curve, track.times, max_slew)
    shift_curve = np.clip(shift_curve, -max_shift, max_shift)

    moved = np.abs(shift_curve) > 0.03
    if not np.any(moved):
        report.notes.append(f"Pitch F0: source {key.upper()} analysed; no contour shift was needed.")
        return x.astype(np.float32)

    out, fallback_count, shifted_count = _render_pitch_shift_curve_ola(
        x, sr, track.times, shift_curve, cfg, cancel=cancel
    )
    if fallback_count:
        report.warnings.append(
            f"Pitch F0: Rubber Band failed in {fallback_count} window(s); those regions were left unshifted."
        )
    report.notes.append(
        f"Pitch F0: source {key.upper()} shifted {shifted_count} window(s), sensitivity {sens:.1f}, "
        f"protect {'on' if protect else 'off'}."
    )
    return _peak_guard(out, x)


def _apply_pitch_center_conform(
    audio: np.ndarray,
    sr: int,
    track: PitchTrack,
    target_f0: np.ndarray,
    cfg: PreMatchSettings,
    amount: float,
    report: PreMatchReport,
    key: SourceKey,
) -> np.ndarray:
    """Retune the whole source by one robust median-F0 offset.

    This is the safer first shipping lane: one pitch-shift operation per source
    instead of many tiny independently shifted windows.  It intentionally
    ignores local contour differences and only makes the pair's pitch centres
    more compatible before morphing.
    """

    x = _as_mono_float(audio)
    if x.size == 0:
        return x.copy()

    ok = track.voiced & (track.f0_hz > 0.0) & (target_f0 > 0.0)
    if not np.any(ok):
        report.warnings.append(f"Pitch Match: source {key.upper()} skipped; no reliable overlap.")
        return x.copy()

    shift = float(np.median(
        12.0 * np.log2(np.maximum(target_f0[ok], 1e-9) / np.maximum(track.f0_hz[ok], 1e-9))
    ))
    shift *= amount
    shift = float(np.clip(shift, -abs(cfg.max_shift_semitones), abs(cfg.max_shift_semitones)))
    if abs(shift) < 0.03:
        return x.astype(np.float32)

    shifted, fallback = _pitch_shift_audio(x, sr, shift)
    if fallback:
        report.warnings.append(
            "Pitch Match: pyrubberband unavailable or failed; pitch conform was skipped."
        )
    return _peak_guard(shifted, x)


def _apply_tone_conform(
    audio: np.ndarray,
    sr: int,
    profile: ToneProfile,
    target_rms: np.ndarray,
    cfg: PreMatchSettings,
    amount: float,
) -> np.ndarray:
    x = _as_mono_float(audio)
    if x.size == 0:
        return x.copy()

    bands = _filterbank(x, sr, profile.band_edges_hz)
    max_gain = 10.0 ** (abs(cfg.tone_max_gain_db) / 20.0)
    out = x.copy()
    t_samples = np.arange(x.size, dtype=np.float64) / float(sr)

    for i, band in enumerate(bands):
        src = np.maximum(profile.rms[i], 1e-8)
        tgt = np.maximum(target_rms[i], 1e-8)
        gain = (tgt / src) ** amount
        gain = np.clip(gain, 1.0 / max_gain, max_gain)
        gain_sr = _curve_sample_rate(profile.times)
        gain = _ballistic_smooth(gain, sr=gain_sr,
                                 attack_ms=cfg.tone_attack_ms, release_ms=cfg.tone_release_ms)
        g = np.interp(t_samples, profile.times, gain, left=gain[0], right=gain[-1])
        # Butterworth analysis bands are not perfectly complementary.  Apply
        # only the deviation from unity so strength==0 / unity-gain matching is
        # a mathematically exact bypass instead of a coloured reconstruction.
        out += band * (g - 1.0)

    return _peak_guard(out, x)


def _apply_loudness_conform(
    audio: np.ndarray,
    profile: LoudnessProfile,
    target_rms: np.ndarray,
    cfg: PreMatchSettings,
    amount: float,
) -> np.ndarray:
    x = _as_mono_float(audio)
    if x.size == 0:
        return x.copy()

    src = np.maximum(profile.rms, 1e-8)
    tgt = np.maximum(_fit_len(target_rms, src.size), 1e-8)
    max_gain = 10.0 ** (abs(cfg.loudness_max_gain_db) / 20.0)
    gain = (tgt / src) ** amount
    gain = np.clip(gain, 1.0 / max_gain, max_gain)
    gain = _ballistic_smooth(
        gain,
        sr=_curve_sample_rate(profile.times),
        attack_ms=cfg.loudness_attack_ms,
        release_ms=cfg.loudness_release_ms,
    )
    out = x * gain
    return _peak_guard(out, x)


def _pitch_strategy_is_f0(cfg: PreMatchSettings) -> bool:
    strategy = str(getattr(cfg, "pitch_strategy", "center")).lower()
    mode = str(getattr(cfg, "mode", "")).lower()
    return strategy in {"f0", "f0_contour", "contour_quality"} or "pitch_f0" in mode


def _refine_f0_with_harmonics(
    frame: np.ndarray,
    sr: int,
    hz: float,
    confidence: float,
    cfg: PreMatchSettings,
) -> Tuple[float, float]:
    if hz <= 0.0 or not np.isfinite(hz):
        return hz, confidence
    # Harmonic support raises confidence when overtones agree with the
    # autocorrelation candidate, but it deliberately does not change the F0.
    # A missing-fundamental octave corrector needs a stronger tracker/Viterbi
    # context; doing it frame-locally is too eager and can halve clean tones.
    support = _harmonic_support(frame, sr, hz, cfg.pitch_harmonics)
    conf = float(np.clip(0.72 * confidence + 0.28 * support, 0.0, 1.0))
    return float(hz), conf


def _harmonic_support(frame: np.ndarray, sr: int, f0: float, harmonics: int) -> float:
    if f0 <= 0.0 or frame.size < 8:
        return 0.0
    y = np.asarray(frame, dtype=np.float64)
    energy = float(np.dot(y, y))
    if energy < 1e-12:
        return 0.0
    spec = np.abs(np.fft.rfft(y))
    if spec.size < 4:
        return 0.0
    bin_hz = sr / float((spec.size - 1) * 2)
    floor = float(np.median(spec)) + 1e-12
    total = 0.0
    wsum = 0.0
    nyq = sr * 0.5
    for k in range(1, max(1, int(harmonics)) + 1):
        freq = f0 * k
        if freq >= nyq * 0.96:
            break
        center = int(round(freq / bin_hz))
        width = max(1, int(round(max(8.0, freq * 0.025) / bin_hz)))
        lo = max(1, center - width)
        hi = min(spec.size, center + width + 1)
        if hi <= lo:
            continue
        mag = float(np.max(spec[lo:hi]))
        weight = 1.0 / np.sqrt(k)
        total += weight * max(0.0, mag - floor)
        wsum += weight
    if wsum <= 0.0:
        return 0.0
    # Map harmonic salience into 0..1. The floor multiplier is intentionally
    # conservative; isolated spectral spikes do not become high-confidence F0.
    return float(np.clip(total / (total + floor * wsum * 8.0), 0.0, 1.0))


def _autocorr_f0(frame: np.ndarray, sr: int, min_lag: int, max_lag: int) -> Tuple[float, float]:
    y = np.asarray(frame, dtype=np.float64)
    y = y - np.mean(y)
    energy = float(np.dot(y, y))
    if energy < 1e-10:
        return 0.0, 0.0
    corr = np.correlate(y, y, mode="full")[len(y) - 1:]
    if corr[0] <= 1e-12:
        return 0.0, 0.0
    search = corr[min_lag:max_lag + 1]
    if search.size == 0:
        return 0.0, 0.0
    idx = int(np.argmax(search)) + min_lag
    # Parabolic refinement around the peak. Noisy/short frames can produce
    # a near-flat parabola whose vertex lands outside the searched lag range;
    # keep both the returned F0 and clarity lookup inside valid correlation bins.
    if 1 <= idx < len(corr) - 1:
        y0, y1, y2 = corr[idx - 1], corr[idx], corr[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            refined = float(idx) + 0.5 * (y0 - y2) / denom
            if np.isfinite(refined):
                idx = float(np.clip(refined, min_lag, max_lag))
    clarity_i = int(np.clip(round(float(idx)), 0, len(corr) - 1))
    clarity = float(corr[clarity_i] / corr[0])
    if not np.isfinite(clarity) or clarity <= 0.0:
        return 0.0, 0.0
    return float(sr / max(idx, 1e-9)), float(np.clip(clarity, 0.0, 1.0))


def _pitch_shift_segment(seg: np.ndarray, sr: int, semitones: float) -> Tuple[np.ndarray, bool]:
    return _pitch_shift_audio(seg, sr, semitones)


def _pitch_shift_audio(audio: np.ndarray, sr: int, semitones: float) -> Tuple[np.ndarray, bool]:
    try:
        import pyrubberband as pyrb
        shifted = pyrb.pitch_shift(audio.astype(np.float32), sr, semitones)
        return _fit_len(np.asarray(shifted, dtype=np.float64), audio.size), False
    except Exception:
        return audio.copy(), True


def _filterbank(audio: np.ndarray, sr: int, edges: Sequence[float]) -> list[np.ndarray]:
    x = _as_mono_float(audio)
    nyq = 0.5 * sr
    clean_edges = sorted(float(e) for e in edges if 20.0 < float(e) < nyq * 0.96)
    if not clean_edges:
        return [x.copy()]

    bands = []
    first = clean_edges[0]
    sos = butter(4, min(first / nyq, 0.96), btype="lowpass", output="sos")
    bands.append(_safe_sosfiltfilt(sos, x))

    for lo, hi in zip(clean_edges[:-1], clean_edges[1:]):
        if hi <= lo:
            continue
        sos = butter(4, [max(lo / nyq, 1e-4), min(hi / nyq, 0.96)], btype="bandpass", output="sos")
        bands.append(_safe_sosfiltfilt(sos, x))

    last = clean_edges[-1]
    sos = butter(4, min(last / nyq, 0.96), btype="highpass", output="sos")
    bands.append(_safe_sosfiltfilt(sos, x))
    return bands


def _safe_sosfiltfilt(sos, x: np.ndarray) -> np.ndarray:
    if x.size < 32:
        return x.copy()
    try:
        return sosfiltfilt(sos, x).astype(np.float64)
    except Exception:
        return x.copy()


def _frame_rms(x: np.ndarray, sr: int, win_n: int, hop_n: int) -> np.ndarray:
    if x.size == 0:
        return np.zeros(1, dtype=np.float64)
    starts = np.arange(0, max(1, x.size - win_n + 1), hop_n, dtype=int)
    if starts.size == 0:
        starts = np.array([0], dtype=int)
    out = np.zeros(starts.size, dtype=np.float64)
    for i, start in enumerate(starts):
        seg = x[start:min(start + win_n, x.size)]
        if seg.size == 0:
            continue
        out[i] = float(np.sqrt(np.mean(seg * seg)))
    return out


def _track_on_source_time(ref: PitchTrack, own: PitchTrack, cfg: PreMatchSettings) -> np.ndarray:
    if ref.f0_hz.size == 0 or own.f0_hz.size == 0:
        return np.zeros_like(own.f0_hz)
    if cfg.time_axis == "seconds":
        x_ref = ref.times
        x_own = own.times
    else:
        x_ref = _normalised_axis(ref.times)
        x_own = _normalised_axis(own.times)
    return np.interp(x_own, x_ref, ref.f0_hz, left=0.0, right=0.0)


def _profile_on_source_time(ref: ToneProfile, own: ToneProfile, cfg: PreMatchSettings) -> np.ndarray:
    if ref.rms.size == 0:
        return np.zeros_like(own.rms)
    if cfg.time_axis == "seconds":
        x_ref = ref.times
        x_own = own.times
    else:
        x_ref = _normalised_axis(ref.times)
        x_own = _normalised_axis(own.times)
    out = np.zeros_like(own.rms)
    for i in range(own.rms.shape[0]):
        src_i = min(i, ref.rms.shape[0] - 1)
        out[i] = np.interp(x_own, x_ref, ref.rms[src_i], left=ref.rms[src_i, 0], right=ref.rms[src_i, -1])
    return out


def _loudness_on_source_time(ref: LoudnessProfile, own: LoudnessProfile, cfg: PreMatchSettings) -> np.ndarray:
    if ref.rms.size == 0:
        return np.zeros_like(own.rms)
    if cfg.time_axis == "seconds":
        x_ref = ref.times
        x_own = own.times
    else:
        x_ref = _normalised_axis(ref.times)
        x_own = _normalised_axis(own.times)
    return np.interp(x_own, x_ref, ref.rms, left=ref.rms[0], right=ref.rms[-1])


def _loudness_envelope(audio: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    x = _as_mono_float(audio)
    if x.size == 0:
        return np.zeros(0, dtype=np.float64)
    # Reflect-mode RMS avoids the boundary energy droop that zero-padded
    # convolution creates.  The asymmetric follower below then gives the user
    # separate attack/release speed controls for gain movement.
    win_ms = max(1.0, min(max(float(attack_ms), 0.0), max(float(release_ms), 0.0)) or 1.0)
    win_n = max(1, int(round(win_ms * 0.001 * sr)))
    rms = np.sqrt(uniform_filter1d(x * x, size=win_n, mode="reflect") + 1e-14)
    return _ballistic_smooth(
        rms,
        sr=float(sr),
        attack_ms=max(float(attack_ms), 0.0),
        release_ms=max(float(release_ms), 0.0),
    )


def _median_dt(times: np.ndarray) -> float:
    t = np.asarray(times, dtype=np.float64)
    if t.size < 2:
        return 0.01
    d = np.diff(t)
    d = d[np.isfinite(d) & (d > 1e-6)]
    return float(np.median(d)) if d.size else 0.01


def _hz_to_semitones(f0: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(np.maximum(np.asarray(f0, dtype=np.float64), 1e-9))


def _interp_invalid_f0(f0: np.ndarray, valid: np.ndarray) -> np.ndarray:
    y = np.asarray(f0, dtype=np.float64).copy()
    good = np.asarray(valid, dtype=bool) & np.isfinite(y) & (y > 0.0)
    if np.count_nonzero(good) == 0:
        return np.ones_like(y)
    if np.count_nonzero(good) == 1:
        return np.full_like(y, float(y[good][0]))
    idx = np.arange(y.size)
    return np.interp(idx, idx[good], y[good])


def _slope_per_second(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    if y.size < 2:
        return np.zeros_like(y)
    t = np.asarray(times, dtype=np.float64)
    dt = _median_dt(t)
    if t.size != y.size:
        t = np.arange(y.size, dtype=np.float64) * dt
    return np.gradient(y, t, edge_order=1)


def _smooth_time_curve(values: np.ndarray, times: np.ndarray, ms: float) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    if y.size < 3 or ms <= 0.0:
        return y.copy()
    dt = _median_dt(times)
    radius = max(1, int(round((ms * 0.001) / max(dt, 1e-6) * 0.5)))
    return _smooth_curve(y, radius)


def _limit_slew(values: np.ndarray, times: np.ndarray, max_st_per_sec: float) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64).copy()
    if y.size < 2 or max_st_per_sec <= 0.0:
        return y
    t = np.asarray(times, dtype=np.float64)
    dt_default = _median_dt(t)

    def _dt(i0, i1):
        if t.size == y.size and np.isfinite(t[i1] - t[i0]):
            return max(float(abs(t[i1] - t[i0])), 1e-6)
        return max(dt_default, 1e-6)

    # Backward pass gives offline lookahead a chance to soften upcoming jumps;
    # final forward pass is the contract that guarantees adjacent deltas stay
    # within max_st_per_sec in playback order.
    for i in range(y.size - 2, -1, -1):
        limit = max_st_per_sec * _dt(i, i + 1)
        delta = np.clip(y[i] - y[i + 1], -limit, limit)
        y[i] = y[i + 1] + delta
    for i in range(1, y.size):
        limit = max_st_per_sec * _dt(i - 1, i)
        delta = np.clip(y[i] - y[i - 1], -limit, limit)
        y[i] = y[i - 1] + delta
    return y


def _bridge_false_runs(mask: np.ndarray, max_gap: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool).copy()
    if max_gap <= 0 or m.size == 0:
        return m
    i = 0
    while i < m.size:
        if m[i]:
            i += 1
            continue
        start = i
        while i < m.size and not m[i]:
            i += 1
        end = i
        if start > 0 and end < m.size and (end - start) <= max_gap:
            m[start:end] = True
    return m


def _remove_short_true_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool).copy()
    if min_run <= 1 or m.size == 0:
        return m
    i = 0
    while i < m.size:
        if not m[i]:
            i += 1
            continue
        start = i
        while i < m.size and m[i]:
            i += 1
        end = i
        if (end - start) < min_run:
            m[start:end] = False
    return m


def _ramp_mask(mask: np.ndarray, ramp_frames: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    out = m.astype(np.float64)
    if ramp_frames <= 1 or m.size == 0:
        return out
    i = 0
    while i < m.size:
        if not m[i]:
            i += 1
            continue
        start = i
        while i < m.size and m[i]:
            i += 1
        end = i
        n = end - start
        r = min(ramp_frames, max(1, n // 2))
        out[start:start + r] *= np.linspace(0.0, 1.0, r, endpoint=False)
        out[end - r:end] *= np.linspace(1.0, 0.0, r, endpoint=False)
    return out


def _render_pitch_shift_curve_ola(
    x: np.ndarray,
    sr: int,
    times: np.ndarray,
    shift_curve: np.ndarray,
    cfg: PreMatchSettings,
    cancel=None,
) -> Tuple[np.ndarray, int, int]:
    win_n = max(512, int(round(sr * cfg.pitch_render_window_ms * 0.001)))
    hop_n = max(128, int(round(sr * cfg.pitch_render_hop_ms * 0.001)))
    if hop_n >= win_n:
        hop_n = max(128, win_n // 4)
    win = np.hanning(win_n).astype(np.float64)
    acc = np.zeros(x.size + win_n, dtype=np.float64)
    norm = np.zeros_like(acc)
    starts = np.arange(0, max(1, x.size), hop_n, dtype=int)
    fallback_count = 0
    shifted_count = 0
    for start in starts:
        _check_cancel(cancel)
        end = start + win_n
        seg = x[start:min(end, x.size)]
        if seg.size < win_n:
            seg = np.pad(seg, (0, win_n - seg.size))
        center_t = (start + 0.5 * win_n) / float(sr)
        shift = float(np.interp(center_t, times, shift_curve, left=0.0, right=0.0))
        if abs(shift) < 0.03:
            shifted = seg
        else:
            shifted, fallback = _pitch_shift_segment(seg, sr, shift)
            fallback_count += int(bool(fallback))
            shifted_count += int(not fallback)
        acc[start:end] += shifted[:win_n] * win
        norm[start:end] += win
    out = acc[:x.size]
    n = norm[:x.size]
    good = n > 1e-8
    out[good] /= n[good]
    out[~good] = x[~good]
    return out, fallback_count, shifted_count


def _smooth_f0(f0: np.ndarray, voiced: np.ndarray, radius: int) -> np.ndarray:
    out = f0.copy()
    if out.size == 0 or radius <= 1:
        return out
    valid = voiced & (out > 0.0)
    if np.count_nonzero(valid) < 2:
        return out
    idx = np.arange(out.size)
    interp = np.interp(idx, idx[valid], out[valid])
    smooth = _smooth_curve(interp, radius)
    out[valid] = smooth[valid]
    return out


def _smooth_curve(x: np.ndarray, radius: int) -> np.ndarray:
    if x.size == 0 or radius <= 1:
        return x.copy()
    n = int(radius) * 2 + 1
    win = np.hanning(n)
    if float(np.sum(win)) <= 0.0:
        return x.copy()
    win /= np.sum(win)
    pad = np.pad(x, (radius, radius), mode="edge")
    return np.convolve(pad, win, mode="valid")


def _ballistic_smooth(curve: np.ndarray, sr: float, attack_ms: float, release_ms: float) -> np.ndarray:
    if curve.size == 0:
        return curve.copy()
    a_c = np.exp(-1.0 / max(attack_ms * 0.001 * sr, 1.0))
    r_c = np.exp(-1.0 / max(release_ms * 0.001 * sr, 1.0))
    out = np.empty_like(curve, dtype=np.float64)
    prev = float(curve[0])
    out[0] = prev
    for i in range(1, curve.size):
        c = a_c if curve[i] > prev else r_c
        prev = c * prev + (1.0 - c) * curve[i]
        out[i] = prev
    return out


def _resample_curve(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if x.size == n:
        return x.copy()
    if x.size == 0:
        return np.zeros(n, dtype=np.float64)
    if x.size == 1:
        return np.full(n, float(x[0]), dtype=np.float64)
    src = np.linspace(0.0, 1.0, x.size)
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, x)


def _curve_sample_rate(times: np.ndarray) -> float:
    t = np.asarray(times, dtype=np.float64)
    if t.size < 2:
        return 1.0
    diffs = np.diff(t)
    diffs = diffs[np.isfinite(diffs) & (diffs > 1e-9)]
    if diffs.size == 0:
        return 1.0
    # NUM2-03 (2026-08-18): this used to clamp the median diff at 1e-3,
    # silently capping the reported rate at 1000 Hz. analyze_loudness
    # emits PER-SAMPLE times (arange(n)/sr, median diff 1/44100), so every
    # loudness-conform ballistic ran with coefficients computed for 1000 Hz
    # applied at 44100 curve samples/s — attack/release 44.1x too fast
    # (measured: a 200 ms release settled in ~10 ms). The >1e-9 filter
    # above already guards the division.
    return float(1.0 / np.median(diffs))


def _mode_has(mode: str, lane: str) -> bool:
    m = str(mode).lower()
    if m == "analysis" or m == "all":
        return True
    parts = [p for p in m.replace("+", "_").replace(",", "_").split("_") if p]
    return lane in parts


def _normalised_axis(times: np.ndarray) -> np.ndarray:
    if times.size <= 1:
        return np.zeros_like(times, dtype=np.float64)
    span = max(float(times[-1] - times[0]), 1e-9)
    return (times - times[0]) / span


def _fit_len(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == n:
        return x
    if x.size > n:
        return x[:n]
    return np.pad(x, (0, n - x.size))


def _peak_guard(out: np.ndarray, ref: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    y = np.asarray(out, dtype=np.float64)
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    ref_pk = float(np.max(np.abs(ref))) if ref.size else 0.0
    limit = min(ceiling, max(ref_pk * 1.5, 0.05))
    if pk > limit > 0.0:
        y = y * (limit / pk)
    return y.astype(np.float32)


def _as_mono_float(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if x.size == 0:
        return np.zeros(0, dtype=np.float64)
    x = x.astype(np.float64, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def _clamp01(v: float) -> float:
    try:
        return float(np.clip(float(v), 0.0, 1.0))
    except Exception:
        return 0.0


def _check_cancel(cancel) -> None:
    if cancel is not None and hasattr(cancel, "is_set") and cancel.is_set():
        # Import lazily so this isolated helper does not pull the algorithm
        # thread pool into analysis-only call sites.
        from engine.algorithms.base import RenderAborted
        raise RenderAborted()
