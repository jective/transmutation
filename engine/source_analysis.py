# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
Source analysis + level matching — the brains behind the Sources-panel
"Analyze Sources" (recommend FFT / overlap / algorithm) and "Level Match"
(RMS or peak balance via the per-source gain sliders) utilities.

Why a separate, non-locked module
---------------------------------
The DSP modules (engine/morph.py, engine/algorithms/*, engine/prematch.py)
stay independent of source analysis. This module is pure, import-only on
prematch, and owns no engine state — every function takes plain numpy buffers or
plain dicts so the whole surface is unit-testable without Flask.

Buffer contract (read carefully — three buffer paths exist)
-----------------------------------------------------------
* Level Match measures the PREVIEW/LIVE buffer (engine/ui_routes::_apply_source_edits
  — trim + reverse + gain) because that is exactly what the source cards audition.
* Analyze Sources measures a CANONICAL ANALYSIS buffer: trimmed + resampled to
  SR_TARGET, WITHOUT reverse / gain / pitch / ADSR / LUFS-normalisation, so the
  recommendation reflects the raw spectral/amplitude content the user can still
  re-balance with Level Match.  LUFS-normalised stage-1 buffers would hide the
  very level mismatch Level Match exists to fix, so we never analyse those.
The route layer is responsible for handing the right buffer to the right call.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

# Import-only from the locked prematch module (no edits there).
from engine.prematch import analyze_pitch


# UI-legal render-param values (mirror templates/_utility_bar.html exactly — the
# validator in set_globals allows 256..131072 but the dropdown does not, so a
# recommendation outside this set would be un-selectable).
LEGAL_FFT     = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
LEGAL_OVERLAP = [2, 4, 8, 16, 32]

# Bump when feature extraction or the rule engine changes shape so a stale
# recommendation (different code version) is rejected on Apply.
ANALYSIS_VERSION = 1

# Apply gates.
CONFIDENCE_FLOOR     = 0.35
MIN_EFFECTIVE_DUR_S  = 0.15
MAX_SILENCE_FRACTION = 0.85

_SILENCE_DBFS = -50.0   # frames quieter than this are "silent" for silence_pct


# ── Duration → FFT cap ────────────────────────────────────────────────────────

def max_fft_for_duration(seconds: float, sr: int = 44100) -> int:
    """Largest UI-legal FFT giving at least ~4 analysis frames of audio.

    Hop ≈ fft/8 at the recommend overlap, so we need fft*8 ≤ samples to clear a
    handful of frames.  Short clips + a huge FFT = a single smeared frame of
    nonsense, so this is a hard clamp applied to every recommendation."""
    max_samples = int(max(0.0, float(seconds)) * int(sr))
    cap = LEGAL_FFT[0]
    for n in LEGAL_FFT:
        if n * 8 <= max_samples:
            cap = n
        else:
            break
    return max(LEGAL_FFT[0], min(LEGAL_FFT[-1], cap))


def _nearest_legal(value: int, legal: Sequence[int]) -> int:
    return min(legal, key=lambda n: abs(n - value))


def _clamp_fft(value: int, duration_cap: int) -> int:
    """Snap to a legal FFT and never exceed the duration cap."""
    snapped = _nearest_legal(int(value), LEGAL_FFT)
    return min(snapped, duration_cap)


# ── Level matching (pure) ─────────────────────────────────────────────────────

def measure_level(buf: np.ndarray, mode: str = "rms") -> float:
    """Linear level of a buffer — RMS or peak (abs-max).  0.0 for empty/silent."""
    x = np.asarray(buf, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    if mode == "peak":
        return float(np.max(np.abs(x)))
    return float(np.sqrt(np.mean(x * x)))


def level_match_plan(
    levels: Mapping[str, float],
    current_gain_db: Mapping[str, float],
    *,
    mode: str = "rms",
    clamp: Tuple[float, float] = (-60.0, 12.0),
) -> Tuple[Dict[str, dict], list]:
    """Plan a level match by adjusting each source's existing gain_db toward a
    common target.

    Target depends on `mode` (owner spec):
      * "rms"  → the GEOMETRIC mean of the measured RMS values (the symmetric
        midpoint in dB; 2026-08-18, was arithmetic).  Each source converges to
        the middle (louder attenuated, quieter boosted only part-way).  Matching
        the quieter source all the way up to the LOUDEST would clip it whenever
        it is the more dynamic (higher-crest) of the two — the middle avoids
        that, and the geometric middle keeps the two moves mirror-images so a
        widely-split pair completes inside the ±12 dB clamp.
      * "peak" → the HIGHEST measured peak ("match to loudest peak"), which is
        safe because peak is already the clip-relevant ceiling.

    `levels` are linear measurements (RMS or peak).  new_gain_db = current_gain
    + 20*log10(target / level), clamped to [-60, +12] dB with a warning when the
    clamp bites.  The level-match route passes the UNGAINED source level with a
    zero current gain, so the result is an ABSOLUTE, source-relative gain and
    alternating RMS/PEAK presses always recompute from the source rather than
    compounding off the prior match.

    Returns (plan, warnings) where plan[key] = {new_gain_db, delta_db, clamped}.
    """
    lo, hi = clamp
    audible = {k: v for k, v in levels.items() if v > 0.0}
    if len(audible) < 2:
        return {}, ["Level match needs at least two non-silent sources."]

    if mode == "peak":
        target = max(audible.values())
    else:
        # GEOMETRIC mean. The arithmetic mean of
        # LINEAR RMS is dominated by the louder source: a 23 dB pair asked
        # the quiet side for +17.4 dB (clamped at +12, warned, match FAILS)
        # and the loud side for only -5.4. The geometric mean is the
        # symmetric midpoint in dB (±11.5 on that pair — inside the clamp,
        # match completes) — and it is what prematch's `middle` reference
        # already uses, for the stated reason that it "keeps loudness
        # ratios symmetric". Two implementations of "middle" disagreed;
        # now they state the same fact.
        target = math.exp(sum(math.log(v) for v in audible.values())
                          / len(audible))
    plan: Dict[str, dict] = {}
    warnings: list = []
    for k, lv in levels.items():
        cur = float(current_gain_db.get(k, 0.0))
        if lv <= 0.0:
            plan[k] = {"new_gain_db": round(cur, 2), "delta_db": 0.0, "clamped": False}
            warnings.append(f"Source {k} is silent — left unchanged.")
            continue
        delta = 20.0 * math.log10(target / lv)
        raw_new = cur + delta
        new = max(lo, min(hi, raw_new))
        clamped = abs(new - raw_new) > 1e-6
        if clamped:
            limit = hi if raw_new > hi else lo
            warnings.append(
                f"Level match clipped — gain hit {limit:+.0f} dB limit on source {k}.")
        plan[k] = {
            "new_gain_db": round(new, 2),
            "delta_db": round(delta, 2),
            "clamped": clamped,
        }
    return plan, warnings


# ── Feature extraction ────────────────────────────────────────────────────────

def _db(x: float) -> float:
    return -120.0 if x <= 1e-12 else 20.0 * math.log10(x)


def _frame_rms(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x)
    if n == 0 or hop <= 0:
        return np.zeros(0)
    nf = max(1, n // hop)
    out = np.empty(nf)
    for i in range(nf):
        seg = x[i * hop:(i + 1) * hop]
        out[i] = math.sqrt(float(np.mean(seg * seg))) if seg.size else 0.0
    return out


def _stft_mag(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Magnitude spectrogram, shape (n_frames, n_fft//2+1).  Hann-windowed."""
    n = len(x)
    if n < n_fft:
        x = np.pad(x, (0, n_fft - n))
        n = len(x)
    win = np.hanning(n_fft)
    starts = range(0, n - n_fft + 1, hop)
    frames = [np.abs(np.fft.rfft(x[s:s + n_fft] * win)) for s in starts]
    if not frames:
        frames = [np.abs(np.fft.rfft(x[:n_fft] * win))]
    return np.asarray(frames)


def extract_source_features(buf: np.ndarray, sr: int) -> dict:
    """Per-source spectral/amplitude features used by the rule engine.

    Cheap-but-honest numpy; pitch/harmonicity delegates to prematch.analyze_pitch
    so the Conform and Analyze surfaces agree on what "pitched" means."""
    x = np.asarray(buf, dtype=np.float64).ravel()
    sr = int(sr)
    feats: dict = {}

    if x.size == 0:
        return {
            "rms_db": -120.0, "peak_db": -120.0, "crest_db": 0.0,
            "silence_pct": 1.0, "effective_duration": 0.0,
            "transient_density": 0.0, "spectral_centroid": 0.0,
            "spectral_bandwidth": 0.0, "spectral_flux": 0.0,
            "stationarity": 0.0, "voiced_fraction": 0.0,
            "pitch_confidence": 0.0, "fundamental_stability": 0.0,
            "tonal_energy_ratio": 0.0,
            "band_low": 0.0, "band_mid": 0.0, "band_high": 0.0,
            "clipping_proximity": False, "duration": 0.0,
        }

    duration = x.size / sr
    rms = math.sqrt(float(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    feats["rms_db"] = round(_db(rms), 2)
    feats["peak_db"] = round(_db(peak), 2)
    feats["crest_db"] = round(_db(peak) - _db(rms), 2) if rms > 0 else 0.0
    feats["clipping_proximity"] = bool(peak >= 10 ** (-0.5 / 20.0))  # within 0.5 dBFS
    feats["duration"] = round(duration, 3)

    # Frame RMS for silence / effective duration / transients.
    hop = max(1, int(sr * 0.010))   # 10 ms hops
    frms = _frame_rms(x, hop)
    if frms.size:
        fdb = 20.0 * np.log10(np.maximum(frms, 1e-12))
        silent = fdb < _SILENCE_DBFS
        feats["silence_pct"] = round(float(np.mean(silent)), 3)
        feats["effective_duration"] = round(float(np.sum(~silent)) * hop / sr, 3)
        # Onset rate: positive RMS derivative peaks above an adaptive threshold.
        d = np.maximum(np.diff(frms, prepend=frms[0]), 0.0)
        if d.max() > 0:
            d = d / d.max()
        thr = max(0.15, float(np.median(d) + 2.0 * np.std(d)))
        onsets = 0
        for i in range(1, len(d) - 1):
            if d[i] > thr and d[i] >= d[i - 1] and d[i] > d[i + 1]:
                onsets += 1
        feats["transient_density"] = round(onsets / max(duration, 1e-6), 3)
    else:
        feats["silence_pct"] = 1.0
        feats["effective_duration"] = 0.0
        feats["transient_density"] = 0.0

    # Spectral moments + flux + stationarity (small fixed FFT regardless of the
    # recommended render FFT — this is analysis, not the morph window).
    n_fft = 2048 if x.size >= 2048 else (1 << max(8, (x.size - 1).bit_length()))
    mag = _stft_mag(x, n_fft, max(1, n_fft // 4))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    frame_energy = mag.sum(axis=1) + 1e-12
    centroid = (mag * freqs).sum(axis=1) / frame_energy
    spread = np.sqrt(((freqs[None, :] - centroid[:, None]) ** 2 * mag).sum(axis=1)
                     / frame_energy)
    feats["spectral_centroid"] = round(float(np.mean(centroid)), 1)
    feats["spectral_bandwidth"] = round(float(np.mean(spread)), 1)
    # Spectral flux: mean positive frame-to-frame magnitude change (normalised).
    if mag.shape[0] > 1:
        magn = mag / (mag.max() + 1e-12)
        flux = np.maximum(np.diff(magn, axis=0), 0.0).sum(axis=1)
        feats["spectral_flux"] = round(float(np.mean(flux)), 4)
        feats["stationarity"] = round(
            float(1.0 / (1.0 + np.std(flux) / (np.mean(flux) + 1e-9))), 3)
    else:
        feats["spectral_flux"] = 0.0
        feats["stationarity"] = 1.0

    # Tri-band energy balance (low <250, mid 250–2k, high >2k Hz).
    total = float(mag.sum()) + 1e-12
    band_low = float(mag[:, freqs < 250].sum()) / total
    band_high = float(mag[:, freqs >= 2000].sum()) / total
    feats["band_low"] = round(band_low, 3)
    feats["band_high"] = round(band_high, 3)
    feats["band_mid"] = round(max(0.0, 1.0 - band_low - band_high), 3)

    # Pitch / harmonicity via prematch (import-only).
    try:
        pt = analyze_pitch(x, sr)
        feats["voiced_fraction"] = round(float(pt.voiced_fraction), 3)
        voiced_conf = pt.confidence[pt.voiced] if np.any(pt.voiced) else np.array([])
        feats["pitch_confidence"] = round(
            float(np.median(voiced_conf)) if voiced_conf.size else 0.0, 3)
        voiced_f0 = pt.f0_hz[pt.voiced] if np.any(pt.voiced) else np.array([])
        if voiced_f0.size and np.median(voiced_f0) > 0:
            feats["fundamental_stability"] = round(
                float(1.0 - min(1.0, np.std(voiced_f0) / np.median(voiced_f0))), 3)
            feats["median_f0_hz"] = round(float(np.median(voiced_f0)), 1)
        else:
            feats["fundamental_stability"] = 0.0
            feats["median_f0_hz"] = 0.0
    except Exception:
        feats["voiced_fraction"] = 0.0
        feats["pitch_confidence"] = 0.0
        feats["fundamental_stability"] = 0.0
        feats["median_f0_hz"] = 0.0

    # Tonal energy ratio — proxy from voiced fraction × pitch confidence.
    feats["tonal_energy_ratio"] = round(
        feats["voiced_fraction"] * feats["pitch_confidence"], 3)
    return feats


def extract_pair_features(fa: dict, fb: dict) -> dict:
    """Relational features between the two sources' feature dicts."""
    def d(key, default=0.0):
        return abs(fa.get(key, default) - fb.get(key, default))

    pair: dict = {}
    pair["rms_diff_db"] = round(d("rms_db"), 2)
    pair["crest_mismatch"] = round(d("crest_db"), 2)
    pair["centroid_diff_hz"] = round(d("spectral_centroid"), 1)
    pair["bandwidth_mismatch"] = round(d("spectral_bandwidth"), 1)
    pair["harmonicity_mismatch"] = round(d("voiced_fraction"), 3)
    td = [fa.get("transient_density", 0.0), fb.get("transient_density", 0.0)]
    lo, hi = min(td), max(td)
    pair["transient_density_ratio"] = round(hi / lo, 2) if lo > 1e-6 else (
        999.0 if hi > 0 else 1.0)

    # Pitch relation enum.
    va, vb = fa.get("voiced_fraction", 0.0), fb.get("voiced_fraction", 0.0)
    fa0, fb0 = fa.get("median_f0_hz", 0.0), fb.get("median_f0_hz", 0.0)
    if va < 0.2 or vb < 0.2:
        relation = "unpitched"
    elif fa.get("fundamental_stability", 0.0) < 0.4 or fb.get("fundamental_stability", 0.0) < 0.4:
        relation = "unstable"
    elif fa0 > 0 and fb0 > 0:
        cents = abs(1200.0 * math.log2(fa0 / fb0))
        relation = "matched" if cents <= 60.0 else "interval"
    else:
        relation = "unpitched"
    pair["pitch_relation"] = relation
    return pair


# ── Confidence ────────────────────────────────────────────────────────────────

def _confidence(fa: dict, fb: dict) -> Tuple[float, dict]:
    """Global + per-metric confidence (0..1).  Low when a source is too short,
    near-silent, or the cues disagree."""
    pitch = min(fa.get("pitch_confidence", 0.0), fb.get("pitch_confidence", 0.0))
    # Transients: clear when at least one side has measurable onset activity.
    tdmax = max(fa.get("transient_density", 0.0), fb.get("transient_density", 0.0))
    transients = min(1.0, tdmax / 6.0) if tdmax > 0 else 0.4
    stationarity = min(fa.get("stationarity", 0.0), fb.get("stationarity", 0.0))
    per_metric = {
        "pitch": round(pitch, 3),
        "transients": round(transients, 3),
        "stationarity": round(stationarity, 3),
    }
    base = float(np.mean([pitch, transients, stationarity]))
    # Penalise short / silent material.
    for f in (fa, fb):
        if f.get("effective_duration", 0.0) < MIN_EFFECTIVE_DUR_S:
            base *= 0.2
        if f.get("silence_pct", 0.0) > MAX_SILENCE_FRACTION:
            base *= 0.3
    return round(max(0.0, min(1.0, base)), 3), per_metric


# ── Rule engine ───────────────────────────────────────────────────────────────

def _recommend_rules(fa: dict, fb: dict, pair: dict) -> dict:
    """Prioritised, first-match-wins rule table → algorithm family + FFT/overlap
    intent (engine_keys, lowercase, matching state['algorithms'] engine_key).

    Returns dict with fft_intent, overlap, primary, alternates, avoid, reasons.
    No experimental engines remain in the roster (2026-08-01)."""
    reasons: list = []
    td = max(fa.get("transient_density", 0.0), fb.get("transient_density", 0.0))
    flux = max(fa.get("spectral_flux", 0.0), fb.get("spectral_flux", 0.0))
    stat = min(fa.get("stationarity", 0.0), fb.get("stationarity", 0.0))
    voiced = max(fa.get("voiced_fraction", 0.0), fb.get("voiced_fraction", 0.0))
    voiced_min = min(fa.get("voiced_fraction", 0.0), fb.get("voiced_fraction", 0.0))
    crest = max(fa.get("crest_db", 0.0), fb.get("crest_db", 0.0))
    relation = pair.get("pitch_relation", "unpitched")

    # 1. Transient-heavy.
    if td >= 4.0 and stat < 0.5 and crest >= 12.0:
        reasons.append("High onset rate and low stationarity — preserve attacks.")
        return dict(fft_intent=2048, overlap=4, primary="granular",
                    alternates=["stft"],
                    avoid=["formant"], reasons=reasons)

    # 2. Modal / ringing.
    if voiced >= 0.4 and stat >= 0.7 and td < 2.0:
        reasons.append("Sustained, harmonic and ringing — long window, resonant family.")
        return dict(fft_intent=16384, overlap=8, primary="sms",
                    alternates=["stft"],
                    avoid=["granular"], reasons=reasons)

    # 3. Polyphonic (harmonic but low/unstable F0 confidence).
    if voiced >= 0.3 and voiced_min < 0.45 and relation in ("interval", "unstable"):
        reasons.append("Harmonic but weak/unstable F0 — polyphonic; avoid mono-pitch engines.")
        return dict(fft_intent=8192, overlap=4, primary="stft",
                    alternates=["erb"],
                    avoid=["sms"], reasons=reasons)

    # 4. Noisy / foley — low harmonicity routes to the texture family whether
    #    the noise is steady (stationary) or transient (foley); harmonicity, not
    #    stationarity, is what separates noise from tone.
    if voiced < 0.25:
        reasons.append("Low harmonicity, aperiodic — textural/foley blend.")
        return dict(fft_intent=4096, overlap=4, primary="granular",
                    alternates=["erb"],
                    avoid=["formant"], reasons=reasons)

    # 5. Smooth + pitched + matched pitch.
    # Primary was TRANSPORT until 2026-10-25. The owner's blind comparison
    # put STFT best on 8/8 approved-corpus ramps, mostly pitched pairs
    # (harp/dobro, related synth tones, qanun/oud), so STFT leads and
    # TRANSPORT stays the first alternate. The long window is kept: it is a
    # property of smooth pitched material, not of the engine.
    if voiced >= 0.35 and stat >= 0.6 and relation == "matched":
        reasons.append("Smooth, pitched and pitch-matched — STFT over a long window.")
        return dict(fft_intent=16384, overlap=8, primary="stft",
                    alternates=["transport", "sms"],
                    avoid=[], reasons=reasons)

    # 6. Smooth + pitched + pitch mismatch (fallback for the pitched-but-rest).
    # STFT primary since 2026-10-25 (owner blind verdict; see branch 5).
    if voiced >= 0.3:
        reasons.append("Pitched with differing pitch/centre — STFT/Transport; consider Conform pitch.")
        return dict(fft_intent=8192, overlap=4, primary="stft",
                    alternates=["transport", "erb"],
                    avoid=[], reasons=reasons)

    # Default — app default engine, balanced window. STFT since 2026-10-25
    # (owner blind verdict, 8/8 over TRANSPORT); was TRN.
    reasons.append("Mixed / inconclusive content — STFT default, balanced window.")
    return dict(fft_intent=8192, overlap=4, primary="stft",
                alternates=["transport", "erb"], avoid=[], reasons=reasons)


# Engine keys we never auto-recommend as primary.
_EXPERIMENTAL = set()   # emptied by the roster change


def recommend(buf_a: np.ndarray, buf_b: np.ndarray, sr: int,
              keys: Tuple[str, str] = ("a", "b")) -> dict:
    """Full Analyze Sources recommendation for an active pair.

    Returns the JSON-serialisable object stored in state['source_analysis'] and
    rendered by the panel.

    A thin wrapper over `recommend_from_features` since 2026-08-08 — see there
    for why. The studio's single call site keeps this signature exactly.
    """
    return recommend_from_features(extract_source_features(buf_a, sr),
                                   extract_source_features(buf_b, sr),
                                   sr, keys)


def recommend_from_features(fa: dict, fb: dict, sr: int,
                            keys: Tuple[str, str] = ("a", "b")) -> dict:
    """Everything `recommend` does AFTER feature extraction.

    Split out for callers that analyse N files PAIRWISE. `recommend` re-extracts
    both buffers on every call, which is right for the studio (one pair, one
    call) and quadratically wrong for batch: at 10 files it did 90 extractions
    where 10 would do — 89% redundant, and the measured cause of a 197.6 s
    synchronous freeze in wizard step 2.

    Everything below the extraction (`extract_pair_features`, `_confidence`,
    `_recommend_rules`, the FFT cap) takes features only and measured 0.0000 s,
    so this split moves no rule, threshold or output shape. A parity test
    asserts `recommend(a, b, sr) == recommend_from_features(fa, fb, sr)` on a
    fixed pair, because duplicated math that must agree is this repo's recurring
    defect and a comment is not enough to hold two paths together.

    ⚠ `sr` still matters here even though no buffer is passed: `max_fft_for_
    duration` uses it for the FFT cap. Hand it the SAME rate the features were
    extracted at, or the cap is computed against a grid the analysis never saw.
    """
    ka, kb = keys
    pair = extract_pair_features(fa, fb)
    confidence, per_metric = _confidence(fa, fb)

    rules = _recommend_rules(fa, fb, pair)

    # Duration cap from the SHORTER effective span (both must clear the window).
    dur = min(fa.get("effective_duration", 0.0) or fa.get("duration", 0.0),
              fb.get("effective_duration", 0.0) or fb.get("duration", 0.0))
    cap = max_fft_for_duration(dur, sr)
    fft = _clamp_fft(rules["fft_intent"], cap)
    overlap = rules["overlap"] if rules["overlap"] in LEGAL_OVERLAP else 4

    warnings = list(rules.get("warnings", []))
    if fft < rules["fft_intent"]:
        warnings.append(
            f"FFT capped to {fft} by source duration ({dur:.2f}s).")
    if min(fa.get("pitch_confidence", 0.0), fb.get("pitch_confidence", 0.0)) < 0.4:
        warnings.append("Pitch confidence low — algorithm choice leans on texture, not pitch.")

    # Mark experimental alternates.
    alternates = [a for a in rules.get("alternates", []) if a != rules["primary"]]
    experimental = [a for a in alternates if a in _EXPERIMENTAL]

    prep: list = []
    if pair.get("pitch_relation") == "interval":
        prep.append("Enable Conform ▸ Pitch F0 if you want a single fused note.")
    if pair.get("rms_diff_db", 0.0) >= 3.0:
        prep.append(
            f"Run Level Match before render — sources differ by "
            f"{pair['rms_diff_db']:.1f} dB.")

    return {
        "analysis_version": ANALYSIS_VERSION,
        "recommended_fft": fft,
        "recommended_overlap": overlap,
        "recommended_algorithms": {
            "primary": rules["primary"],
            "alternates": alternates,
        },
        "experimental_alternates": experimental,
        "avoid_algorithms": rules.get("avoid", []),
        "confidence": confidence,
        "per_metric_confidence": per_metric,
        "source_features": {ka: fa, kb: fb},
        "pair_features": pair,
        "reasons": rules.get("reasons", []),
        "warnings": warnings,
        "prep_suggestions": prep,
    }


def apply_allowed(analysis: Optional[dict]) -> Tuple[bool, str]:
    """Gate for /source/analyze/apply.  Returns (ok, reason)."""
    if not analysis:
        return False, "No analysis to apply — run Analyze Sources first."
    if analysis.get("confidence", 0.0) < CONFIDENCE_FLOOR:
        return False, "Confidence too low to apply — re-trim or pick manually."
    feats = analysis.get("source_features", {}) or {}
    for k, f in feats.items():
        if f.get("effective_duration", 0.0) < MIN_EFFECTIVE_DUR_S:
            return False, f"Source {k.upper()} is too short to analyse reliably."
        if f.get("silence_pct", 0.0) > MAX_SILENCE_FRACTION:
            return False, f"Source {k.upper()} is mostly silent — trim to the sound first."
    return True, ""


# ── Region hash (stale detection) ─────────────────────────────────────────────

def _audio_fingerprint(raw: Optional[bytes]) -> str:
    """Cheap, stable fingerprint of a source's raw bytes.

    Length + head + middle + tail. The middle slice closes the staleness
    hole that occurs with matching endpoints:
    with head/tail only, replacing just the interior of a file — same
    length, same first/last 4 KiB — evaded stale detection and let Apply
    act on a recommendation computed from audio the user no longer has.
    """
    if not raw:
        return "none"
    n = len(raw)
    head = raw[:4096]
    mid = raw[(n // 2) - 2048:(n // 2) + 2048] if n > 4096 else b""
    tail = raw[-4096:]
    h = hashlib.sha256()
    h.update(str(n).encode())
    h.update(head)
    h.update(mid)
    h.update(tail)
    return h.hexdigest()[:16]


def region_hash(state: Mapping) -> str:
    """Hash of everything that changes analysis OUTPUT.

    Includes trim/reverse/gain/pitch/enabled/is_active + audio fingerprint per
    source, the active slot order, channels, length and ANALYSIS_VERSION.  Does
    NOT include FFT/overlap/algorithm (those are outputs, not inputs)."""
    channels = state.get("channels", 2)
    if channels == 4:
        slots = ["A", "B", "C", "D"]
    else:
        slots = [k for k in (state.get("source_slots") or []) if k]
    sources = {}
    for k in slots:
        src = state["sources"].get(k, {})
        sources[k] = {
            "trim_start": round(float(src.get("trim_start", 0.0) or 0.0), 6),
            "trim_end": round(float(src.get("trim_end", 1.0) or 1.0), 6),
            "reversed": bool(src.get("reversed")),
            "gain_db": round(float(src.get("gain_db", 0.0) or 0.0), 3),
            "pitch": int(src.get("pitch", 0) or 0),
            "enabled": bool(src.get("enabled")),
            "is_active": bool(src.get("is_active")),
            "audio_fingerprint": _audio_fingerprint(src.get("_audio_bytes")),
        }
    payload = {
        "channels": channels,
        "source_slots": slots,
        "sources": sources,
        "length": round(float(state.get("length", 0.0) or 0.0), 4),
        "analysis_version": ANALYSIS_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()
