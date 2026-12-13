# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
SPECTRAMORPHH — Modulation Matrix
Envelope followers on source audio → modulate any engine parameter over time.

Architecture:
  1. compute_envelope(audio, sr)  →  normalised float64 array (one value per hop)
  2. ModMatrix.get(target, base, min, max, frame, n_frames)  →  modulated value
  3. ModMatrix is constructed per render from user-supplied routes + pre-computed envelopes

Modulation sources:  amplitude envelope of source A / B / C / D,
                     a synthetic LFO (synth_lfo), or an independent
                     ADSR envelope (synth_env) — the latter two ride as
                     a spec on the route dict and are synthesized into
                     per-route synthetic envelope keys in __init__, so
                     the morph.py call signature is unchanged.
Modulation targets:  morph_alpha, xy_x, xy_y, amp_amount,
                     filter_cutoff, filter_adsr_amount, sat_drive,
                     comp_threshold, comp_ratio,
                     reverb_mix, delay_mix, delay_feedback,
                     delay_time_ms, delay_tone, sub_amount, sat_mix
"""
import numpy as np
from engine.adsr import generate_adsr


# ─── Envelope follower ────────────────────────────────────────────────────────

def compute_envelope(audio, sr, attack=0.005, release=0.05, hop=512):
    """
    Ballistic envelope follower.  Returns normalised array of length ≈ len(audio)//hop.
    attack / release in seconds.

    Returns an empty array for zero-length input — callers already treat
    `np.array([])` as the "no envelope" sentinel, so this matches the contract
    without forcing every caller to guard against empty stage-1 sources.
    """
    audio = np.asarray(audio)
    if audio.size == 0:
        return np.array([], dtype=np.float64)

    a_c = np.exp(-1.0 / max(attack  * sr, 1.0))
    r_c = np.exp(-1.0 / max(release * sr, 1.0))

    lvl = np.abs(audio.astype(np.float64))
    env = np.empty_like(lvl)
    env[0] = lvl[0]
    prev = lvl[0]
    for i in range(1, len(lvl)):
        c    = a_c if lvl[i] > prev else r_c
        prev = c * prev + (1.0 - c) * lvl[i]
        env[i] = prev

    # Downsample to hop frames
    n_frames = max(1, len(env) // hop)
    fe = np.array([env[i * hop: min((i + 1) * hop, len(env))].mean()
                   for i in range(n_frames)])

    pk = fe.max()
    if pk > 1e-10:
        fe /= pk
    return fe


# ─── Spectral flux (transient strength) ──────────────────────────────────────

def compute_spectral_flux(audio, sr, n_fft=2048, hop=512):
    """
    Spectral flux — useful as a transient-strength modulation source.
    Returns normalised array of length ≈ len(audio)//hop.
    """
    from numpy.fft import rfft
    from scipy.signal import get_window
    win = get_window('hann', n_fft)
    prev = np.zeros(n_fft // 2 + 1)
    flux = []
    for i in range(0, len(audio) - n_fft, hop):
        frame = audio[i:i + n_fft] * win
        mag   = np.abs(rfft(frame))
        flux.append(np.sqrt(np.sum(np.maximum(mag - prev, 0) ** 2)))
        prev  = mag
    out = np.array(flux, dtype=np.float64)
    if out.size == 0:
        return out
    pk  = out.max()
    if pk > 1e-10:
        out /= pk
    return out


# ─── LFO source ────────────────────────────────────────────────

LFO_WAVES = ('sine', 'triangle', 'saw', 'square', 'sh')
LFO_RESOLUTION = 4096  # samples across the full render timeline [0,1)


def synth_lfo(wave='sine', cycles=1.0, phase=0.0, bipolar=True,
              seed=0, n=LFO_RESOLUTION):
    """Synthesize an LFO modulation envelope across the render timeline.

    Unlike the audio-derived envelope followers, the LFO is a function
    of *normalised render position* t ∈ [0, 1). `cycles` is the number
    of complete oscillations over the whole render (length-independent
    — the right model for an offline render, and it lets the UI show a
    live Hz readout = cycles / length without the engine needing to
    know seconds). This is why no render-length plumbing reaches here:
    the LFO is generated at a fixed resolution and ModMatrix.get()'s
    existing frame→sample resample maps it onto the actual frame grid.

    Returns float64 array length `n`:
      bipolar=True  → [-1, 1]  (swings both directions around base —
                                the default; what musicians expect)
      bipolar=False → [0, 1]   (unipolar, matches the envelope-follower
                                convention; only pushes one direction)

    ModMatrix.get() applies `base + env*amount*(hi-lo)` (or the octave
    variant for filter_cutoff); a bipolar env therefore sweeps both
    sides of the base value, a unipolar env only above it.
    """
    wave = str(wave).lower()
    if wave not in LFO_WAVES:
        wave = 'sine'
    cycles = max(0.0, float(cycles))
    phase  = float(phase) % 1.0

    t    = np.linspace(0.0, 1.0, n, endpoint=False)
    ph   = cycles * t + phase           # phase measured in cycles
    frac = ph - np.floor(ph)            # [0,1) within-cycle position

    if wave == 'sine':
        u = 0.5 * (1.0 + np.sin(2.0 * np.pi * ph))
    elif wave == 'triangle':
        # 0 at frac=0, 1 at frac=0.5, 0 at frac=1
        u = 1.0 - np.abs(2.0 * frac - 1.0)
    elif wave == 'saw':
        u = frac                        # rising ramp 0→1 each cycle
    elif wave == 'square':
        u = (frac < 0.5).astype(np.float64)
    else:  # 'sh' — sample & hold: one seeded random value per cycle
        rng   = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        ncyc  = int(np.floor(cycles)) + 2
        vals  = rng.random(ncyc)
        idx   = (np.floor(ph).astype(int)) % ncyc
        u     = vals[idx]

    u = np.asarray(u, dtype=np.float64)
    if bipolar:
        return 2.0 * u - 1.0
    return u


# ─── Independent envelope source (#3) ──────────────────────────────────────────

ENV_RESOLUTION = 4096  # samples across the full render timeline [0,1)


def synth_env(attack=0.1, decay=0.0, sustain=1.0, release=0.1,
              attack_tension=0.0, release_tension=0.0, n=ENV_RESOLUTION):
    """Synthesize an independent ADSR modulation envelope.

    This is the user-drawable counterpart to the audio-derived envelope
    followers: a mod source whose shape is decoupled from any sample's
    amplitude. The motivating case — fade an effect in/out without
    inheriting the sample's own attack/release.

    Like the LFO (synth_lfo), the envelope is a function of *normalised
    render position* t ∈ [0, 1): attack / decay / release are FRACTIONS
    of the whole render (attack=0.1 → fade in over the first 10 %),
    sustain is the hold level [0, 1]. This is length-independent (no
    render-length plumbing reaches the engine) — generate_adsr is called
    with sr == n so one "second" spans the full timeline and the seconds
    args behave as fractions. ModMatrix.get()'s frame→sample resample
    maps the fixed-resolution curve onto the actual frame grid.

    Returns a unipolar [0, 1] float64 array length `n` (envelopes only
    push one direction around the base value, the musical expectation for
    a fade; route `amount` sign inverts it if you want a fade-down).
    """
    a = float(np.clip(attack,  0.0, 1.0))
    d = float(np.clip(decay,   0.0, 1.0))
    s = float(np.clip(sustain, 0.0, 1.0))
    r = float(np.clip(release, 0.0, 1.0))
    at = float(np.clip(attack_tension,  -1.0, 1.0))
    rt = float(np.clip(release_tension, -1.0, 1.0))
    env = generate_adsr(n, n, attack=a, decay=d, sustain=s, release=r,
                        attack_tension=at, release_tension=rt)
    return np.asarray(env, dtype=np.float64)


# ─── ModMatrix ────────────────────────────────────────────────────────────────

# All known targets with (min, max) for modulation scaling.
#
# ⚠ SYNC CONTRACT. These bounds are not only the
# modulation depth — ModMatrix.get() ends every route with
#   np.clip(result + mod * (hi - lo), lo, hi)
# so the moment ANY route targets a parameter, the parameter's BASE value is
# re-clamped into the range below. Where this table disagrees with
# ui_routes._FX_PARAM_RANGES (which governs the UI and presets), adding a route
# silently changes the sound of a patch. Keep the two in sync, and treat this
# table as part of the contract already declared at ui_routes.py's
# _FX_PARAM_RANGES — it was written to cover the per-effect _finite clamps but
# never named this file.
#
# Still out of sync, deliberately, pending an owner decision on direction
# (both ways alter existing patches, so this is a sonic call not a typo):
#   sat_drive   here 0.0-1.0   vs _FX_PARAM_RANGES 0.0-4.0
#   comp_ratio  here 1.0-20.0  vs _FX_PARAM_RANGES 1.0-100.0
TARGET_RANGES = {
    'morph_alpha':       (0.0,   1.0),
    # 'crossfade' retired 2026-08-09 with the Bias slider. It offset the
    # morph envelope; 'morph_alpha' overrides it outright and is the
    # strictly more expressive destination.
    'xy_x':              (0.0,   1.0),
    'xy_y':              (0.0,   1.0),
    'amp_amount':        (0.0,   2.0),
    # 20000 -> 22050: _FX_PARAM_RANGES allows the full band to
    # Nyquist, so routing cutoff used to drag a 21 kHz base value down to 20 k.
    # Widening to match costs nothing sonically — the extra 2 kHz is above the
    # audible band and the filter is fixed 12 dB/oct — and removes the silent
    # re-clamp. The two ambiguous cases are noted in the header above.
    'filter_cutoff':     (20.0,  22050.0),
    'filter_adsr_amount':(-10000.0, 10000.0),
    'sat_drive':         (0.0,   1.0),
    'comp_threshold':    (-60.0, 0.0),
    'comp_ratio':        (1.0,   20.0),
    # FX wet/dry + delay-feedback throws.
    # All linear (default kind): mix params are perceptually uniform [0,1];
    # delay_feedback tops out at 0.95 (effects.py also clamps in-loop so a
    # modulated route can't self-oscillate).
    'reverb_mix':        (0.0,   1.0),
    'delay_mix':         (0.0,   1.0),
    'delay_feedback':    (0.0,   0.95),
    'delay_time_ms':     (1.0,   5000.0),
    # Delay tone (warmth throws),
    # subharmonic level (weight-on-impact), saturation wet/dry (controllable
    # warmth). All linear [0,1].
    'delay_tone':        (0.0,   1.0),
    'sub_amount':        (0.0,   1.0),
    'sat_mix':           (0.0,   1.0),
    # Continuous morph-stage depth destinations.
    # NMF timbre (W-basis) / rhythm (H-activation) blend depth
    # imprint (carrier→modulator envelope blend). Only bite when the relevant
    # algorithm (NMF / VOC) is active; linear [0,1].
    'nmf_timbre_alpha':  (0.0,   1.0),
    'nmf_rhythm_alpha':  (0.0,   1.0),
    # ── Per-frame modulation ────────────────
    # Per-frame ALGORITHM parameters. These are reachable only because each
    # is already a closure constant consumed inside its engine's frame
    # function — see base.param_track. Ranges MIRROR the UI declarations in
    # ui_state._ALGORITHM_DEFS exactly; a mismatch would let a route drive a
    # value the panel cannot show.
    #
    # trn_warp is the pick of them: 0 = plain crossfade, 1 = full
    # frequency-axis morph, on the DEFAULT engine. Routed from a MORPH
    # source it is "how much morph" as a curve over the render.
    'trn_warp':          (0.0,   1.0),
    'stft_power':        (1.0,   6.0),
    'sms_res_warp':      (0.0,   1.0),
    # Integer-valued. base.param_track rounds; they STEP under a fast
    # modulator, so slew limiting belongs upstream.
    'sms_peaks':         (16.0,  1024.0),
    # 128 → 48, mirroring the UI cap
    # in ui_state._ALGORITHM_DEFS. fmt_order is a LIVE destination — formant.py
    # builds a per-frame order track from it — so leaving the mod range at 128
    # after capping the panel would let a route sweep the render into the
    # measured all-fallback zone (≥56: ≤0.6 % of frames convert on all six
    # configurations measured) part-way through, with the post-render warning
    # as the only place it ever showed up. That is precisely the "control that
    # lies" the paragraph above says these ranges exist to prevent.
    'fmt_order':         (4.0,   48.0),
    # ERB regularisation spans two decades, so it is perceptually
    # logarithmic — the same argument that makes filter_cutoff 'octave'
    # rather than 'linear'. Linear scaling here would spend almost the whole
    # travel of a route in the top decade and read as a dead control for
    # most of its range.
    'erb_reg':           (1e-5,  1e-3),
}

# (Per-algorithm mix destinations — `alg_<engine_key>_mix`,
#  one linear [0,1] target per registered engine — were registered here
#  until 2026-08-01. They died with the Advanced blend mixer.
#  A mix weight is only meaningful when two or more engines render
#  in parallel, and that path is gone. Modulating a lone engine's relative
#  weight was always mathematically inert; the engine used to warn about it.
#  Stored routes naming these targets are accepted and ignored.)

# Per-target modulation scaling kind.
#
# Linear (additive) scaling: result = clip(base + env*amount*(hi-lo)).
# Makes sense for params with small numeric ranges where each step is
# perceptually uniform — sat_drive [0, 1], comp_threshold dB, etc.
#
# Octave (multiplicative): result = clip(base * 2^(env*amount*MAX_MOD_OCTAVES)).
# Required for frequency-domain params with huge linear ranges that
# span many octaves. filter_cutoff covers 20 Hz - 20 kHz ≈ 10 octaves;
# the old linear scaling made amount=0.5 add 9990 Hz regardless of
# base, so a base of 100 Hz jumped to 10090 Hz (~7 octaves) while a
# base of 8000 Hz crawled to 17990 Hz (~1 octave). Musically broken.
# Octave scaling makes amount=0.5, env=1.0 multiply the base by
# 2^(0.5*4) = 4 (two octaves up) regardless of base — matching how
# every musician thinks about filter sweeps.
#
# filter_adsr_amount stays linear by intent: its range is symmetric
# around zero (negative = ADSR drops cutoff), multiplicative breaks
# at base=0 (a common default) and inverts on sign cross.
# The main concern was filter_cutoff itself. Mod-matrixing the ADSR amount
# is a rare workflow.
#
# BACKWARD COMPATIBILITY: this is a semantic change for any saved
# preset that routed `filter_cutoff`. Old behavior added a fixed Hz
# delta; new behavior multiplies by a base-relative factor.
# The old linear scaling broke at low cutoff values.
TARGET_MOD_KIND = {
    'filter_cutoff': 'octave',
    # See the TARGET_RANGES note. Two decades of travel is
    # the same shape of problem filter_cutoff has, and gets the same answer.
    #
    # An earlier note here incorrectly claimed a
    # full-depth route "covers 16x of the 100x range rather than all of it".
    # It reaches ALL of it: from the 1e-4 default, +-MAX_MOD_OCTAVES lands on
    # 1.6e-3 and 6.25e-6, both OUTSIDE the (1e-5, 1e-3) range, so the clip to
    # (lo, hi) is what stops it. What is actually true is that the ends arrive
    # early — at |env*amount| = log2(10)/4 = 0.83 — so the outer ~17% of the
    # control's travel clips. Worth knowing, and worth NOT "fixing" by raising
    # MAX_MOD_OCTAVES: that constant is shared with filter_cutoff.
    'erb_reg': 'octave',
    # everything else defaults to 'linear'
}
MAX_MOD_OCTAVES = 4.0  # amount=±1 env=1 → multiply by 2^±4 (16× or 1/16×)


class ModMatrix:
    """
    routes: list of dicts  {source, target, amount}
      source : 'a' | 'b' | 'c' | 'd'
      target : one of TARGET_RANGES keys
      amount : float  [-1, 1]  (negative = inverted)

    envelopes: dict  {key: np.ndarray}  — pre-computed, normalised [0,1]
    """
    def __init__(self, routes, envelopes):
        self.envelopes = envelopes or {}
        # v0.91 (2026-05-29) — envelope-source case normalization.
        # The UI stores route sources as 'A'..'D' (uppercase, from the
        # mod-matrix dropdown) but the stage-1 envelope dict is keyed
        # lowercase 'a'..'d' (sources are lowercased in
        # ui_routes._build_sources). Without normalizing, get() does
        # envelopes.get('A') → None and EVERY UI-created mod route
        # silently no-ops. The only reason this wasn't caught earlier:
        # the unit test happened to construct routes with lowercase
        # 'a'. We copy each route dict (so the lowercase rewrite doesn't
        # leak back into the caller's UI state) and lowercase the
        # source key for envelope lookup.
        cleaned = []
        for i, r in enumerate(routes or []):
            if abs(float(r.get('amount', 0))) <= 1e-6:
                continue
            r = dict(r)
            src = r.get('source')
            if isinstance(src, str) and src.lower() == 'env':
                # #3 — independent ADSR envelope source. Same mechanism as
                # the LFO below: synthesize from the route's embedded `env`
                # spec, stash under a per-route synthetic key, point the
                # route at it. Keeps the morph.py call
                # `ModMatrix(mod_routes, envelopes)` unchanged.
                spec = r.get('env') or {}
                key  = '_env%d' % i
                self.envelopes[key] = synth_env(
                    attack          = spec.get('attack', 0.1),
                    decay           = spec.get('decay', 0.0),
                    sustain         = spec.get('sustain', 1.0),
                    release         = spec.get('release', 0.1),
                    attack_tension  = spec.get('attack_tension', 0.0),
                    release_tension = spec.get('release_tension', 0.0),
                )
                r['source'] = key
            elif isinstance(src, str) and src.lower() == 'lfo':
                # LFO source. Synthesize the waveform from
                # the route's embedded lfo spec and stash it under a
                # per-route synthetic envelope key, then point the route
                # at that key. Keeping the spec on the route (rather than
                # a separate ModMatrix arg) means the existing
                # morph.py call `ModMatrix(mod_routes, envelopes)` needs
                # ZERO changes.
                # Per-route LFO specs also let two routes
                # run independent LFOs.
                spec = r.get('lfo') or {}
                key  = '_lfo%d' % i
                self.envelopes[key] = synth_lfo(
                    wave    = spec.get('wave', 'sine'),
                    cycles  = spec.get('cycles', 1.0),
                    phase   = spec.get('phase', 0.0),
                    bipolar = spec.get('bipolar', True),
                    seed    = spec.get('seed', 0),
                )
                r['source'] = key
            elif isinstance(src, str):
                r['source'] = src.lower()
            cleaned.append(r)
        self.routes = cleaned

    def get(self, target, base_value, frame_idx, n_frames):
        """Return modulated parameter value at frame_idx.

        Scaling depends on TARGET_MOD_KIND[target]:
          'octave' (filter_cutoff): multiplicative by 2^(env*amount*MAX_MOD_OCTAVES)
          'linear' (default):       additive of env*amount*(hi-lo)
        """
        if not self.routes:
            return base_value
        lo, hi  = TARGET_RANGES.get(target, (0.0, 1.0))
        kind    = TARGET_MOD_KIND.get(target, 'linear')
        result  = float(base_value)
        for route in self.routes:
            if route.get('target') != target:
                continue
            env = self.envelopes.get(route['source'])
            if env is None or len(env) == 0:
                continue
            fi  = min(int(frame_idx * len(env) / max(n_frames, 1)), len(env) - 1)
            mod = env[fi] * float(route['amount'])
            # Drop a non-finite contribution before
            # it reaches 2**/clip. np.clip(NaN) returns NaN, so a malformed env
            # bin would otherwise poison the result on BOTH the octave and
            # linear paths. Normal env∈[0,1]·amount∈[-1,1] is always finite →
            # byte-identical.
            if not np.isfinite(mod):
                continue
            if kind == 'octave':
                # Clamp the octave shift BEFORE the exponential. With mod∈[-1,1]
                # this is a no-op (byte-identical); a malformed-but-finite mod
                # (e.g. an out-of-range env) would otherwise make 2**(mod*4)
                # overflow to inf and pin the result to `hi`. Bounding the
                # exponent keeps the per-route factor in [2^-4, 2^4].
                octaves = float(np.clip(mod, -1.0, 1.0)) * MAX_MOD_OCTAVES
                result = float(np.clip(result * (2.0 ** octaves), lo, hi))
            else:
                result = float(np.clip(result + mod * (hi - lo), lo, hi))
        return result

    def has_target(self, target):
        return any(r.get('target') == target for r in self.routes)
