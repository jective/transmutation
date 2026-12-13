# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
import copy, io as _io, threading, time
import numpy as np
import soundfile as sf

from engine import render_estimate
from engine.algorithms import STFT_DOMAIN
from engine.config import SR_TARGET, DEFAULT_FFT, DEFAULT_OVERLAP
# The legal overlap rungs, for detail_ladder() below. source_analysis does
# not import this module, so this direction is cycle-free.
from engine.source_analysis import LEGAL_OVERLAP

_lock = threading.Lock()

# Source-card waveform resolution. 2026-08-06: was 144, which never FIT.
# `.wave .bars` draws one 1px-gutter bar per sample into a 332px box, so 144
# bars needed 441px and the grid overflowed by 109px — clipped at both ends by
# `.wave { overflow: hidden }`, hiding 17 bars off each edge. Users saw the
# middle 76% of every file while the trim handles were positioned against the
# full 100%, so the picture and the handles were on different mappings.
#
# The CSS is now fluid (`repeat(144 -> N, minmax(0, 1fr))`), which makes
# overflow impossible at ANY column width — that is the actual fix and it does
# not depend on this number. This constant is the RESOLUTION, chosen so the
# fluid tracks land on the ~2px bar the design draws: with a 322px content box
# and (n-1) 1px gutters, bar = (322 - (n-1)) / n, so n=108 gives 1.99px.
# Effective detail is unchanged in practice — 110 bars were actually being
# drawn before; these 108 just cover the whole file instead of the middle.
#
# Safe to retune: the waveform and the ADSR envelope are both generated from
# this one constant, and _source_card.html now tolerates a stored waveform
# that is longer than a freshly generated env rather than 500ing.
SOURCE_WAVEFORM_BARS = 108


def source_compatibility(source, render_length, target_sr=SR_TARGET):
    """Return truthful pre-render conversions for one loaded source.

    The duration rules mirror the render path: material longer than LENGTH is
    truncated, while material below 98% of LENGTH has a content-free tail.
    Trim is included because it changes the usable duration before those rules.
    """
    if not source.get('filename'):
        return []
    messages = []
    try:
        sr = int(source.get('sample_rate') or target_sr)
    except (TypeError, ValueError):
        sr = target_sr
    if sr > 0 and sr != target_sr:
        messages.append({
            'kind': 'resample',
            'text': f'Resample: {sr:,} Hz → {target_sr:,} Hz before morph.',
        })

    try:
        channels = max(1, int(source.get('channels') or 1))
    except (TypeError, ValueError):
        channels = 1
    if channels > 1:
        label = 'Stereo input' if channels == 2 else f'{channels}-channel input'
        messages.append({
            'kind': 'downmix',
            'text': f'{label} will be downmixed to mono before morph.',
        })

    try:
        duration = max(0.0, float(source.get('duration') or 0.0))
        trim_start = min(1.0, max(0.0, float(source.get('trim_start', 0.0))))
        trim_end = min(1.0, max(0.0, float(source.get('trim_end', 1.0))))
        usable = duration * max(0.0, trim_end - trim_start)
        target = max(0.0, float(render_length or 0.0))
    except (TypeError, ValueError):
        usable = target = 0.0
    if usable > 0.0 and target > 0.0:
        if usable > target:
            messages.append({
                'kind': 'duration_long',
                'text': (f'Usable source is {usable:.1f} s; render uses the first '
                         f'{target:.1f} s and truncates the rest.'),
            })
        elif usable < target * 0.98:
            messages.append({
                'kind': 'duration_short',
                'text': (f'Usable source is {usable:.1f} s vs {target:.1f} s render; '
                         'the tail after source content fades or decays.'),
            })
    return messages

_ALGORITHM_DEFS = [
    {'code': 'STFT', 'engine_key': 'stft',       'mix': 1.0, 'params': [
        {'key': 'power',  'label': 'POWER',  'value': 1.0,   'kind': 'number',
         'min': 1.0, 'max': 6.0, 'step': 0.1,
         'helper': 'spectral contrast · 1.0=neutral (default) · 2.0=peak emphasis · 4.0=glassy/metallic (folded from SIN, consolidation 2026-08-01)'}],
     'helper': 'IF-tracking phase vocoder · POWER 1.0 renders unchanged'},
    # NOTE: STFT is the app-start default morph — its mix is 1.0 above while
    # every other algorithm starts at 0.0. Owner decision 2026-10-25, on the
    # first BLIND comparison: STFT was picked best on 8/8 approved-corpus
    # ramps against TRANSPORT ENDPOINT and TRANSPORT IF (WARP 1). TRN had been
    # the default since 85040c5 (2026-06-17), on an un-blinded verdict for a
    # "fusion" synth later measured inert (98a8964). TRN stays one click away
    # as a frequency-warp engine; presets that pin it are unchanged.
    {'code': 'SMS',  'engine_key': 'sms',         'mix': 0.0,
     "helper": "sinusoids + residual · the top spectral peaks are tracked as partials and MIGRATE toward their nearest match in the other source, so they glide in frequency rather than fading out while a new one fades in underneath · the noise floor is carried on a shared distribution (the same optimal-transport primitive TRN uses) so both beds fuse into one texture instead of both surviving audibly at the midpoint",
     'params': [
        {'key': 'peaks',  'label': 'PEAKS',  'value': 256,   'kind': 'number',
         'min': 16, 'max': 1024, 'step': 1,
         'helper': 'sinusoidal peak count · how much of the sound is treated as '
                   'tuned partials rather than noise bed · the cap only bites '
                   'when the spectrum actually HAS that many peaks, so large '
                   'FFTs feel it and small ones do not'},
        # surfaced. The engine has read
        # sms_res_warp since 2026-06-19 and it was reachable only through
        # preset JSON, so the whole residual-fusion decision was invisible in
        # the UI: 1.0 (the shipped default) carries BOTH noise floors onto the
        # shared McCann quantile grid so the textures FUSE, while 0.0 is the
        # byte-identical legacy crossfade where both survive at alpha 0.5 as a
        # dyadic texture. That is exactly the "both noises at once" axis this
        # control exists to expose, so hiding it was backwards.
        #
        # ⚠ The default sits at the TOP of the range, so a mod route can only
        # sweep it DOWNWARD (a positive amount just clips). That is inherent to
        # a boundary default and the bipolar amount control makes it reachable.
        {'key': 'res_warp', 'label': 'RESIDUAL', 'value': 1.0, 'kind': 'number',
         'min': 0.0, 'max': 1.0, 'step': 0.01,
         'helper': 'noise-bed treatment · 1.0 (default) transports both '
                   'residuals onto a shared quantile grid so the two noise '
                   'floors FUSE · 0.0 is the legacy crossfade, where both '
                   'floors survive together at the midpoint'},
        # The residual bed above is
        # carried on the SAME optimal-transport primitive TRN uses, so it
        # inherits the same endpoint-vs-interval coupling defect: cumulative
        # sums describe the END of each discrete mass interval, and moving a
        # whole bin by where its endpoint lands leaves part of that bin's mass
        # at the source bin instead of at the barycentre. INTERVAL transports
        # the interval itself, so the fused residual's centre of mass arrives
        # where displacement interpolation says it must.
        #
        # Flattens to sms_coupling — its OWN key, not TRN's: engines here do
        # not read each other's alg_params, and one shared key would make the
        # TRN select silently retune SMS. transport._coupling_of already parses
        # this key case-insensitively and resolves a MISSING or junk value to
        # 'endpoint', which is the byte-identical legacy path, so a state or
        # preset written before this control existed renders unchanged.
        {'key': 'coupling', 'label': 'COUPLING', 'value': 'ENDPOINT',
         'kind': 'select', 'options': ['ENDPOINT', 'INTERVAL'],
         'helper': 'how the two noise beds are coupled when RESIDUAL fuses '
                   'them · ENDPOINT (default) = the established mapping, '
                   'which leaves part of a band’s energy behind where the two '
                   'residuals disagree · INTERVAL = exact mass-interval '
                   'transport: each band of one bed is matched to the band of '
                   'the other that holds the same share of the noise floor, '
                   'not to where its running total happens to end · the beds '
                   'interlock differently (measured: the 2-way render changes '
                   'by 20% relative RMS) but the fused bed’s centre of mass '
                   'barely moves, because this residual law gathers density '
                   'and does not conserve mass · a different sound, not a '
                   'repair of a broken one, and the default stays ENDPOINT '
                   'until it has been listened to'}]},
    {'code': 'FMT',  'engine_key': 'formant',     'mix': 0.0,
     "helper": "LPC cross-synthesis · splits each frame into an excitation (the fine, buzzy detail) and a spectral envelope (the resonant shape — vocal tract, instrument body), blends the two envelopes and the two excitations separately, then remultiplies · genuine cross-synthesis, not a spectral crossfade",
     'params': [
        # The ORDER
        # cap was 128 and the helper said "LPC order", which is the control
        # naming itself. Measured by the Tier-3 FORMANT lane and recorded as
        # formant.LSF_COVERAGE_MEASURED (ORDER 4…128 × FFT {2048, 4096} × three
        # 10 s sources, full 861-frame grid): 4–32 converts every frame of every
        # file; 40 (the default, unchanged) is whole on both real recordings and
        # 0.818 on a pure tone at FFT 2048; 48 is the LAST order at which any
        # measured material clears the engine's own 0.75 fallback threshold
        # (balloon 0.935/0.963, didge 0.07/0.084); 56 and above is all-fallback
        # (≤0.6 % accepted) on all six configurations — the user picks FORMANT
        # and gets the plain envelope blend for the whole render, which is the
        # dissolve this engine exists to avoid.
        #
        # So max is 48, not 128 (which advertised a measured-dead range and only
        # disclosed it after the render was paid for) and not 40 (which would
        # delete a setting the balloon is 94–96 % covered at). The remaining
        # uncertainty — whether YOUR source converts at 40 or 48 — is not
        # answerable from a table, so it is answered by the COVERAGE readout
        # beside this control, which runs the engine's own conversion and its
        # own acceptance gate on the loaded sources BEFORE the render.
        #
        # engine/modmatrix.py's `fmt_order` range mirrors this cap; the two are
        # pinned together by tests/test_algorithm_mod_destinations.py.
        {'key': 'order',  'label': 'ORDER',  'value': 40,    'kind': 'number',
         'min': 4, 'max': 48, 'step': 1,
         'helper': 'LPC order · spectral resolution of the formant envelope — '
                   'low is a broad vowel-like shape, high tracks individual '
                   'resonances · 4-32 converted every frame of every file '
                   'measured; 40 (default) is whole on real recordings and '
                   '~82% on a pure tone; 48 is the last order any measured '
                   'material survives · ABOVE 48 the conversion fails on all '
                   'measured material and every frame reverts to the plain '
                   'envelope blend, which is the dissolve this engine exists '
                   'to avoid — the COVERAGE readout beside this control is '
                   'the number for YOUR source'}]},
    {'code': 'TRN',  'engine_key': 'transport',   'mix': 0.0,
     "helper": "optimal-transport spectral interpolation · builds each source's cumulative spectral-energy distribution and finds, for every bin, its equal-quantile counterpart in the other, then carries both onto a shared grid before blending · energy TRAVELS to where the matching energy sits rather than both fading in place, which is closer to a glissando than to a crossfade",
     'params': [
        # The SYNTH (fusion/legacy) select was removed 2026-07-30.
        # The two options were measured
        # bit-equivalent (normalised diff RMS 4e-8 — float roundoff), so the
        # control advertised a phase-coherence lever that did nothing. The
        # engine ignores a stored trn_synth, and restore merges by this LIVE
        # bank, so old states/presets carrying it load clean.
        {'key': 'warp',   'label': 'WARP',   'value': 0.5,   'kind': 'number',
         'min': 0.0, 'max': 1.0, 'step': 0.01,
         'helper': 'CDF warp strength · 0 = plain crossfade · 1 = full frequency-axis morph'},
        # Transport Energy mode (spec 2026-07-12) — additive spectral-mapping
        # domain. ENERGY = conserve spectral power as transported mass; the
        # default since 2026-07-19 (owner-approved). MAGNITUDE = the established
        # warp sound, byte-identical to the historical path, kept selectable.
        # Flattens to trn_domain; a state/preset MISSING the field entirely
        # still resolves to MAGNITUDE at the engine (legacy-state protection).
        {'key': 'domain', 'label': 'TRANSPORT', 'value': 'ENERGY', 'kind': 'select',
         'options': ['MAGNITUDE', 'ENERGY'],
         'helper': 'spectral mapping · ENERGY (default) = conserves spectral power when regions stretch/compress (steadier partial balance) · MAGNITUDE = the established warp character (byte-identical legacy sound) · a different sound, not automatically better'},
        # How a bin's mass is coupled to the
        # other spectrum. ENDPOINT is the shipped mapping: cumulative sums
        # describe the END of each discrete mass interval, and moving a whole
        # bin by where its endpoint lands leaves part of that bin's mass
        # behind. Measured on equal-level bin-centred tones at WARP 1,
        # alpha 0.5: the barycentric first moment is 89.72 Hz off, and in the
        # delta fixture half the power stays at the source bin instead of
        # arriving at the midpoint. INTERVAL transports the interval, so the
        # first moment lands where displacement interpolation says it must.
        #
        # Flattens to trn_coupling; a state or preset missing the field
        # resolves to ENDPOINT at the engine, which is the byte-identical
        # legacy path — the default is unchanged until the owner has listened.
        {'key': 'coupling', 'label': 'COUPLING', 'value': 'ENDPOINT', 'kind': 'select',
         'options': ['ENDPOINT', 'INTERVAL'],
         'helper': 'how spectral mass is coupled between the two sources · ENDPOINT (default) = the established mapping, which leaves part of a bin’s energy behind where the two spectra disagree (measured 89.72 Hz off) · INTERVAL = exact mass-interval transport, so the centre of mass arrives at the right place · a different sound, not a repair · the default stays ENDPOINT by the owner’s ear (2026-09-07: often alike, but INTERVAL fails to resolve particularly complex material where ENDPOINT keeps trying)'}]},
    # Default changed to MORPH/MORPH
    # so VOC FOLLOWS the morph envelope out of the box (owner decision — the old
    # asymmetric A/B default silently ignored the morph slider, a UX trap).
    # Classic cross-synthesis is now opt-in: set carrier=A, modulator=B.
    {'code': 'NMF',  'engine_key': 'nmf',         'mix': 0.0,
     "helper": "non-negative matrix factorization · factorizes the magnitude spectrogram into a small basis of spectral ‘atoms’ (timbre) and an activation matrix (when each fires — rhythm), then interpolates the two INDEPENDENTLY: source A's rhythm dressed in B's timbre, the reverse, or anything between · builds its own representation, so it does not share the FFT grid · falls back to STFT if scikit-learn is unavailable or the factorization fails",
     'params': [
        {'key': 'k',            'label': 'RANK',   'value': 16,  'kind': 'number',
         'min': 2, 'max': 128, 'step': 1,
         'helper': 'decomposition rank'},
        # These were 0–1 number sliders
        # defaulting to 0.5, which OVERRODE the engine's −1 "follow the morph
        # envelope" sentinel → NMF's timbre (W·H magnitude, the dominant
        # character) was frozen 50/50 regardless of morph position (owner's
        # ears-confirmed bug). Now a select defaulting to FOLLOW (→ −1 → track
        # the morph slider); the numeric options DECOUPLE that dimension and pin
        # it at a fixed A↔B blend. A 0–1 slider can't represent the −1 sentinel,
        # hence the select (mirrors VOC's carrier/modulator MORPH option).
        {'key': 'timbre_alpha', 'label': 'TIMBRE', 'value': 'FOLLOW', 'kind': 'select',
         'options': ['FOLLOW', '0.00', '0.25', '0.50', '0.75', '1.00'],
         'helper': 'timbre = spectral character (NMF W·H bases) · FOLLOW tracks the morph slider · 0.00=all-A timbre … 1.00=all-B timbre (a fixed value DECOUPLES timbre from the morph)'},
        {'key': 'rhythm_alpha', 'label': 'RHYTHM', 'value': 'FOLLOW', 'kind': 'select',
         'options': ['FOLLOW', '0.00', '0.25', '0.50', '0.75', '1.00'],
         'helper': 'rhythm = activation timing (NMF H gains over time) · FOLLOW tracks the morph slider · 0.00=all-A timing … 1.00=all-B timing (a fixed value DECOUPLES rhythm from the morph)'},
        # Atom pairing selector. Which of
        # A's decomposed atoms morphs into which of B's. Legacy pairs by shared
        # energy rank (the historical sort); Spectral re-pairs B's atoms to A's
        # by timbral similarity; Spectral+Rhythm adds the activation-envelope
        # cost (Hungarian assignment). Deterministic + preset-stored. Default
        # = Legacy (owner will ear-rank the modes on the sample pack).
        {'key': 'pairing', 'label': 'PAIRING', 'value': 'Legacy', 'kind': 'select',
         'options': ['Legacy', 'Spectral', 'Spectral+Rhythm'],
         'helper': 'which A atom morphs into which B atom · Legacy=by energy rank (historical) · Spectral=by timbral shape · Spectral+Rhythm=timbral shape + activation timing (Hungarian match)'},
        # Tier-3 DTW activation alignment (2026-08-19). The engine shipped
        # this default-ON with no control (the opposite of how
        # trn_synth shipped, and unreachable from the UI). DTW stays the
        # default — it is the fix — but the pre-alignment mapping needs to be
        # reachable without editing preset JSON.
        {'key': 'align', 'label': 'ALIGN', 'value': 'DTW', 'kind': 'select',
         'options': ['DTW', 'Linear'],
         'helper': "how B's activation timeline maps onto A's · DTW=onset-matched (B's events land on A's event grid; falls back to a plain stretch when too few onsets match) · Linear=plain time-stretch (pre-2026-08-19 behaviour)"},
        # max_iter was read by the
        # engine (default 500) but reachable only via preset JSON; tol was
        # hardcoded 1e-4. Both now exposed. tol is a discrete select (raw
        # numeric/log field is a UX footgun and fragments the decomposition
        # cache). Framed as detail / render time.
        {'key': 'max_iter', 'label': 'MAX ITER', 'value': 500, 'kind': 'number',
         'min': 200, 'max': 5000, 'step': 1,
         'helper': "factorization passes · the 'didn't converge' warning means raise this · >2000 renders for minutes on long sources"},
        {'key': 'tol', 'label': 'TOL', 'value': '1e-4', 'kind': 'select',
         'options': ['1e-3', '1e-4', '1e-5', '1e-6'],
         'helper': 'convergence tightness · 1e-3 fast · 1e-4 default · 1e-5 fine · 1e-6 max (cleaner, less-smeared, slower)'}]},
    {'code': 'GRN',  'engine_key': 'granular',    'mix': 0.0,
     "helper": "corpus-based grain reconstruction · slices source B into short grains and builds a feature corpus for them (loudness, spectral centroid, bandwidth, flatness, timbre shape), then for every output time-slot picks the best-matching B grain for what A is doing at that moment · a granular mosaic that follows A's rhythm in B's material · builds its own representation, so it does not share the FFT grid",
     'params': [
        # A GRN render hung at 0.05.
        # Engine variable is grain_ms with formula `grain_ms * SR_TARGET /
        # 1000` (engine/algorithms/granular.py:166-167), so the param is
        # MILLISECONDS, not seconds. UI default 0.05 = 0.05 ms = 2 samples
        # per grain → hundreds of thousands of grains → hang. Default 40 ms
        # matches the engine fallback and the original granular literature
        # (Roads — typical grain ≈ 20–60 ms).
        {'key': 'size',   'label': 'SIZE',   'value': 40,   'kind': 'number',
         'min': 5, 'max': 500, 'step': 1,
         'helper': 'grain size (ms) · 20–60 typical · <5 thrashes'},
        {'key': 'jitter', 'label': 'JITTER', 'value': 0.1,  'kind': 'number',
         'min': 0.0, 'max': 1.0, 'step': 0.01,
         'helper': 'selection randomness'},
        # Engine already reads + clamps
        # grn_match_mode (granular.py); 4 modes confirmed (MFCC is a
        # legitimate creative option, not dropped). Pure UI exposure — no
        # granular.py change. Creative lever (grain-matching basis), not quality.
        {'key': 'match_mode', 'label': 'MATCH', 'value': 'RMS', 'kind': 'select',
         'options': ['RMS', 'TONE', 'MFCC', 'HYBRID'],
         'helper': 'grain-matching basis · RMS=energy · TONE=pitch/spectral · MFCC=timbre-shape · HYBRID=all'},
        {'key': 'seed',   'label': 'SEED',   'value': 42,   'kind': 'seed',
         'unlocked': False, 'helper': 'RNG seed for determinism'}]},
    {'code': 'ERB',  'engine_key': 'erb',         'mix': 0.0,
     'helper': 'psychoacoustic envelope transfer · ERB critical-band filterbank · log-domain blend · Tikhonov-regularised reconstruction',
     'params': [
        {'key': 'bands', 'label': 'BANDS', 'value': 40, 'kind': 'number',
         'min': 20, 'max': 80, 'step': 1,
         'helper': '20=broad envelope · 80=detailed timbre'},
        {'key': 'reg',   'label': 'REG',   'value': 0.0001, 'kind': 'number',
         'min': 0.00001, 'max': 0.001, 'step': 0.00001,
         'helper': 'Tikhonov regularisation · higher=smoother/stabler'}]},
    # CQT log-frequency morph (EXPERIMENTAL
    # spike). Audio-domain: magnitude morph on the geometric CQT grid +
    # Griffin-Lim resynthesis (no icqt, no phase interpolation). Pitch-
    # coherent. Listen for artefacts before enabling by default.
    {'code': 'PAR',  'engine_key': 'partial',     'mix': 0.0,
     # Cost claim re-measured 2026-08-11 (bellbirds+strangzz, 10 s out, shipped
     # defaults, warmed process, min of 3): PARTIAL 4.50 s vs STFT 0.37 s = 12x,
     # next-slowest SMS 2.34 s. The retired "10-25x / ~50 s" was never measured
     # at the shipped grid; a 5.7x correction offered the same day compared
     # PARTIAL against a COLD STFT, whose first render in a process pays ~0.35 s
     # of FFT warm-up — noise against 4.5 s, but it doubles a 0.37 s one.
     # tests/test_partial_ui_registration.py::TestCostClaim pins this against
     # the same sentence in docs/USER_GUIDE.md so the two cannot drift.
     'helper': 'EXPERIMENTAL · sinusoidal partial tracking · pairs A and B partials and transports them, with a separate noise-residual lane · by far the slowest engine (about 12× STFT, and roughly double SMS which is next — though a 10 s morph still renders in a few seconds) · NOT in the STFT domain, so blending it with the STFT family sums audio rather than spectra',
     'params': [
        # 'transport' and RESIDUAL 'transport' are defaults TOGETHER and
        # are meant to stay together — the two lanes have to agree about what
        # morphing means. 'blend' is kept
        # because the measurement that refutes it should stay reproducible.
        {'key': 'envelope', 'label': 'ENVELOPE', 'value': 'transport',
         'kind': 'select', 'options': ['off', 'blend', 'transport'],
         'helper': 'spectral envelope imposed on both lanes · transport = relocate spectral mass, the default and the match for RESIDUAL transport · blend = conventional interpolation · off = the pre-F21 path, where the two lanes morph independently and disagree'},
        {'key': 'envelope_strength', 'label': 'ENV AMT', 'value': 1.0,
         'kind': 'number', 'min': 0.0, 'max': 1.0, 'step': 0.01,
         'helper': 'how strongly the morphed envelope is imposed · 0 disables the envelope stage whatever ENVELOPE says · 1.0 = full'},
        # FOLD: matched_travel (bool) + unmatched (str). 'matched+free' is
        # unmatched migration, which DEFAULTS OFF — on the one pair where it fires it moved
        # the alpha=0.5 envelope from 5.11 to 5.26 dB off target, slightly
        # WORSE. Selectable, not on by default until it earns it by ear.
        {'key': 'travel', 'label': 'TRAVEL', 'value': 'matched',
         'kind': 'select', 'options': ['off', 'matched', 'matched+free'],
         'helper': 'which partials may move · matched = only partials paired between A and B, the default (F22b — most pairs on chaotic material never coexist, so this lets them travel anyway) · matched+free = unmatched partials also migrate along the residual map (F22a — speculative, no measured benefit yet) · off = partials crossfade in place'},
        # FOLD: residual (bool) + residual_mode (str).
        {'key': 'residual_lane', 'label': 'RESIDUAL', 'value': 'transport',
         'kind': 'select', 'options': ['transport', 'crossfade', 'off'],
         'helper': 'the noise bed · transport = the noise TRAVELS with the morph, the default · crossfade = the original behaviour, kept for A/B · off = no residual lane at all, sinusoids only'},
        {'key': 'max_partials', 'label': 'PARTIALS', 'value': 64,
         'kind': 'number', 'min': 8, 'max': 128, 'step': 1,
         'helper': 'maximum tracked partials per source · 64 default · higher models more of the sound as sinusoids and is slower; lower leaves more to the residual lane'}]},
]

def _make_source(id_letter):
    return {
        # is_active = COMPUTED "in the render set" (loaded AND enabled AND, in
        # 2-way, occupying a morph slot). `enabled` = user intent (letter
        # button); set True on upload when a slot is free.
        'id': id_letter, 'filename': '', 'is_active': False, 'enabled': False,
        'duration': 0.0, 'sample_rate': 44100, 'channels': 1,
        'sample_count': 0, 'waveform': [],
        'adsr': {'atk': 0.0, 'dcy': 0.0, 'sus': 1.0,
                 'rel': 0.0, 'a_tn': 0.0, 'r_tn': 0.0},
        'pitch': 0, 'reversed': False,
        # Per-source gain in dB. Range -60..+12 in
        # the UI (treated as mute at the low end), applied as a
        # multiplier 10**(gain_db/20) by _apply_source_gain at the end of
        # _prep_stage1 in engine/morph.py — after import hygiene (resample /
        # trim / peak safety) and BEFORE every musical process, so AGC,
        # conform, modulation envelopes, algorithms and energy matching all
        # see the gained source level.
        # this comment used to say the opposite — "at the END of _prep_stage2
        # … so AGC reads natural-level reference audio" — describing neither
        # the placement nor the rationale the engine actually implements.
        # morph.py::_apply_source_gain's own docstring is the authority.
        # Round-trip in presets is handled by an explicit
        # branch in engine/ui_routes.py::_load_state (search 'gain_db').
        'gain_db': 0.0,
        'trim_start': 0.0,    # 0..1 normalized over the loaded audio
        'trim_end':   1.0,    # 0..1; end > start; engine slices accordingly
        # Owner 2026-08-13: "a function that allows a sample to loop - but not
        # loop back to the start i want scrub back and forth." 'off' | 'pingpong'.
        # When 'pingpong', morph.py extends a source SHORTER than the render by
        # REFLECTING it instead of leaving the tail to each algorithm's own
        # idea of what happens past the content (NMF hard-zeroes, Wavelet tiles,
        # the STFT family decays from zero-padded frames — three different
        # answers to the same question). Default 'off' keeps every existing
        # render byte-identical.
        'loop_mode': 'off',
        # True when `_sync_pingpong_for_length` set loop_mode rather than the
        # user. Display + notice only; the engine never reads it.
        '_loop_auto': False,
        '_audio_bytes': None,  # raw bytes · NOT passed to templates
        # Conform (pre-morph match) RESULT, status-only (cards show results, not
        # controls). Set by the Pre-render pass in
        # ui_routes from the prematch report. 'raw' = un-conformed (chip dim),
        # 'prematched' = lane applied (chip lit, click reverts), 'skipped' = a
        # lane was gated out (warn pill). conform_note is the short readout
        # ("pitch 82%" or "pitch unreliable — tone only").
        'conform_status': 'raw',
        'conform_note': '',
    }

def _default_fx_chain():
    """The six Stage-2 slots, all starting HIDDEN.

    Owner 2026-07-25: the chain used to open with all six slots listed and
    five of them greyed-out/bypassed, which read as clutter — the user asked
    for an empty chain that they populate deliberately via the + buttons.
    Each slot is seeded hidden AND bypassed, exactly the state remove_fx
    leaves a slot in ("invisible AND silent"), so the render skips them
    (ui_routes render path checks `not bypassed and not hidden`) and
    "+ RESTORE EFFECT" can bring them back one at a time.

    NOTE this also makes a default Stage-2 render DRY — the compressor used
    to be un-bypassed out of the box and is no longer applied unless added.
    """
    return _hide_all([
        {'id': 'compressor', 'slot_id': 'compressor', 'effect_type': 'compressor', 'order': 0,
         'code': 'COMPRESSOR', 'name': 'Compressor',
         'identity': 'purple', 'bypassed': False,
         # "vintage" claimed a modelling character the DSP
         # does not have: this is a clean feed-forward compressor with a soft
         # knee. The summary now names what it actually is.
         'summary': 'soft knee · −18 dB · 4:1 · auto-gain',
         'params': {'thr': -18.0, 'ratio': 4.0, 'knee': 6.0,
                    'atk': 0.010, 'rel': 0.100, 'auto_gain': True},
         'readout': {'gr_avg': 0.0, 'gr_peak': 0.0, 'engaged_pct': 0.0,
                     'makeup': 0.0, 'in_db': 0.0, 'out_db': 0.0},
         'io_curve_path': 'M0,140 L200,0'},
        {'id': 'filter', 'slot_id': 'filter', 'effect_type': 'filter', 'order': 1,
         'code': 'FILTER', 'name': 'Filter',
         'identity': 'cyan', 'bypassed': True,
         'summary': 'lpf · 1000 Hz',
         'params': {'mode': 'lpf', 'cutoff': 1000, 'q': 0.7,
                    'adsr_amount': 0.0,
                    'adsr': {'atk': 0.0, 'dcy': 0.0,
                             'sus': 1.0, 'rel': 0.0}},
         'readout': {'in_db': 0.0, 'out_db': 0.0,
                     'peak_db': 0.0, 'atten_db': 0.0},
         'io_curve_path': ''},
        {'id': 'saturation', 'slot_id': 'saturation', 'effect_type': 'saturation', 'order': 2,
         'code': 'SATURATION', 'name': 'Saturation',
         'identity': 'orange', 'bypassed': True,
         'summary': 'tape · 0.50 drive',
         # Removed 'output': 0.8. Engine apply_saturation
         # signature is mode/drive/wet only (engine/effects.py L310-312);
         # the UI/state 'output' value was never wired through the Stage-2
         # translation. Post-saturation makeup gain is post-v1 work
         # (would require an engine signature change).
         'params': {'mode': 'tape', 'drive': 0.5, 'mix': 1.0},
         'readout': {'in_db': 0.0, 'out_db': 0.0,
                     'peak_db': 0.0, 'crest_db': 0.0},
         'io_curve_path': ''},
        # Three new Stage-2 effects, bypassed by
        # default (like filter/saturation) so the chain starts identical
        # to before. Param keys match the engine apply_* signatures
        # exactly (engine/effects.py), so render_stage_2 passes them
        # straight through with no translation branch. All static (no
        # mod-matrix targets) for v1.
        {'id': 'reverb', 'slot_id': 'reverb', 'effect_type': 'reverb', 'order': 3,
         'code': 'REVERB', 'name': 'Reverb',
         'identity': 'reverb', 'bypassed': True,
         'summary': 'room 0.50 · mix 0.30',
         'params': {'room_size': 0.5, 'damping': 0.5,
                    'pre_delay': 0.0, 'mix': 0.30},
         'readout': {'in_db': 0.0, 'out_db': 0.0},
         'io_curve_path': ''},
        {'id': 'tapedelay', 'slot_id': 'tapedelay', 'effect_type': 'tapedelay', 'order': 4,
         'code': 'TAPEDELAY', 'name': 'Tape Delay',
         'identity': 'tape', 'bypassed': True,
         'summary': '350 ms · fb 0.40 · mix 0.35',
         'params': {'time_ms': 350.0, 'feedback': 0.40,
                    'wow_flutter': 0.25, 'tone': 0.5,
                    'drive': 0.3, 'mix': 0.35},
         'readout': {'in_db': 0.0, 'out_db': 0.0},
         'io_curve_path': ''},
        {'id': 'subharmonic', 'slot_id': 'subharmonic', 'effect_type': 'subharmonic', 'order': 5,
         'code': 'SUBHARMONIC', 'name': 'Subharmonic',
         'identity': 'sub', 'bypassed': True,
         'summary': 'both · amt 0.50',
         'params': {'mode': 'both', 'amount': 0.5,
                    'tone': 0.3, 'mix': 1.0,
                    # Owner item (2026-06-03) — follower speed (ms).
                    'attack': 20.0, 'release': 20.0},
         'readout': {'in_db': 0.0, 'out_db': 0.0},
         'io_curve_path': ''},
    ])


def _hide_all(chain):
    """Mark every seeded slot hidden + bypassed (see _default_fx_chain)."""
    for item in chain:
        item['hidden'] = True
        item['bypassed'] = True
    return chain


def _make_default_state():
    return {
        # Owner decision 2026-08-06 — was 16384 / 4x. What the ear reacts to is
        # the WINDOW and the HOP, and 16384/4 is 371 ms of window on a 93 ms
        # hop: the smeariest usable corner of the ladder. Two mechanisms, both
        # worse at long windows and neither improved by them:
        #   · the window IS the smear. Magnitude interpolation happens per
        #     frame, so a 371 ms frame averages the two sources over 371 ms and
        #     no temporal identity finer than that survives into the morph.
        #     That is the "sounds like a crossfade" complaint.
        #   · peak_locked_phase takes the dominant source's phase at each
        #     spectral peak. Two partials detuned by dF decorrelate by dF*T
        #     cycles across one window: at 16384 a 2 Hz detune is 0.74 cycles
        #     (the interpolated phase is noise), at 4096 it is 0.19.
        # 4096 = 93 ms window / 11.6 ms hop at 44.1 k, and its 10.8 Hz bins
        # resolve harmonics down to ~43 Hz — the bottom of a bass guitar, which
        # is what rules out 2048 (~86 Hz, blind to the whole bottom octave) as
        # the general default despite sounding better on transient material.
        # 8x because the morph invents magnitudes neither source had; the frame
        # is inconsistent and overlap-averaging is what removes the artefact.
        # WOLA here divides by a running sum of w**2 (algorithms/base.ola), so
        # gain is exact at any overlap and raising it costs nothing but CPU.
        # Returns are spent by 8x: the residual is dominated by the CORRELATED
        # error from the deterministic phase rule, which averaging cannot touch.
        # Cost vs the old default is ~1.7x (8x the frames, each FFT ~4.7x
        # cheaper by N log2 N). Content-specific overrides still come from
        # source_analysis.recommend(); this is only the cold-start value.
        'fft': DEFAULT_FFT, 'overlap': DEFAULT_OVERLAP,
        'length': 2.0, 'channels': 2,
        # Owner QA 2026-07-26 — 2.0 s is a placeholder, not a choice. Until
        # the user sets a length themselves, loading audio retunes it to the
        # SHORTEST active source's full duration (see _autoset_length in
        # ui_routes). This flag is what stops that helpfulness from
        # overwriting a deliberate value; it latches the first time a posted
        # length actually differs from the current one.
        'length_user_set': False,
        'preset_name': '', 'active_preset': None, 'presets': [],
        'sample_rate': 44100,
        'device_out': 'System Default',
        'audio_devices': ['System Default'],
        'sounddevice_available': False,
        'sources': {k: _make_source(k) for k in ['A', 'B', 'C', 'D']},
        # The two 2-way "morph slots" (alpha-0 end, alpha-1 end),
        # each an enabled source letter or None. Enabling fills the first open
        # slot ("swaps with the last open space"); disabling frees it. The morph
        # traverses slot0 → slot1; the envelope Y axis sets direction. 4-way
        # ignores this (all four sources enabled; corners fixed A/B/C/D).
        'source_slots': [None, None],
        # Analyze Sources / Level Match (2026-06-19). source_analysis holds the
        # last recommendation object (analysis_id, region_hash, recommended FFT/
        # overlap/algorithms, confidence, reasons…) emitted by /source/analyze so
        # the panel can repaint after a full-page refresh and /source/analyze/apply
        # can verify staleness. undo_stack is the bounded, per-tab history for
        # deliberate workspace mutations; it is live UI state only (never saved
        # in presets). undo_hint is the quiet utility-bar acknowledgement.
        'source_analysis': None,
        'undo_stack': [],
        # redo_stack mirrors undo_stack. _push_undo clears it on each new
        # action because a redo entry describes a state
        # that is no longer reachable once something else has changed.
        'redo_stack': [],
        'undo_hint': '',
        'preprocess': {
            # Legacy ENV-Follow keys retired from the UI 2026-06-12 (folded into
            # Conform below). Kept in state so old presets restore without
            # KeyErrors and the migration shim can read them; no live code path
            # writes them any more.
            'env_follow': False, 'env_dir': 'A ▸ B',
            'smooth': 20, 'agc': 'off', 'agc_atk': 50, 'agc_rel': 200,
            # Conform (pre-morph matching) — pair-level controls, single source
            # of truth. 2-way only; the loudness
            # mode supersedes ENV Follow. conform_smooth is a 0..1 macro that
            # drives the loudness follower's attack/release via a curve in
            # ui_routes._smooth_to_ballistics (default 0.35 ≈ 10/80 ms).
            # DEFAULT 'loudness' since 2026-08-18.
            # The sample library spans 23 dB of RMS and the morph is
            # a magnitude lerp, so with conform off the nominal 50/50 point
            # had one source contributing -14.2 dB (measured) — a crossfade
            # with a haze, not an amalgamation. The loudness lane is
            # length-preserving, runs after ModMatrix envelope extraction,
            # and needs no pitch tracker. Pitch lanes stay opt-in (the F0
            # tracker has no octave correction yet).
            'conform_mode': 'loudness',     # off/loudness/tone/pitch/pitch_f0/pitch_tone/pitch_f0_tone
            'conform_reference': 'middle',  # middle/first/second
            'conform_strength': 0.5,        # 0..1 master amount
            'conform_smooth': 0.35,         # 0..1 → ballistics / F0 contour stability
            'conform_pitch_sensitivity': 5.0,   # 0..10; high values trust/force patchy F0
            'conform_pitch_protect': True,      # source-agency guard; off enables mangle mode
        },
        # Morph-stage modulation matrix. FX targets moved OUT of here into
        # s['fx']['modmatrix'] —
        # this store now carries morph-stage targets only (morph_alpha /
        # crossfade / xy_x / xy_y / amp_amount).
        'algorithms': copy.deepcopy(_ALGORITHM_DEFS),
        # (`alg_slots` — the 3-entry blend-membership
        #  list — was removed 2026-08-01 with the Advanced blend mixer.
        #  `algorithms` remains the canonical bank; membership is now
        #  just "whichever single engine has mix 1.0".)
        # Algorithm-picker reshape — CODE of the single active morph engine
        # (the radiogroup's source of truth). STFT is the default morph
        # (owner decision 2026-10-25; TRN was, from 85040c5 until then). The
        # picker template falls back to the highest-mix bank entry, else
        # 'STFT', so this renders correctly even for pre-reshape presets that
        # never stored the field.
        'morph_algorithm': 'STFT',
        'modmatrix': {'routes': []},
        # ADDRESSABLE MODULATORS. One shared
        # registry of {id, kind, spec} dicts, referenced by route `source`
        # from EITHER matrix store — shared deliberately, because a route
        # MOVES between stores when retargeted across the Morph/Effects
        # divide (set_modroute), and a per-store registry would strand its
        # modulator behind. Two routes naming the same id share ONE
        # modulator; edits reach both. LFO specs store `rate_hz`
        # — ui_routes converts to the engine's cycles-over-render AT RENDER
        # TIME, where length is known, so `synth_lfo` and the
        # `ModMatrix(routes, envelopes)` calls never change shape.
        'modulators': [],
        # 'truncation' (an empty string, forever) sat here until the orphan
        # sweep of 2026-08-02. It was initialised, passed to build_context and
        # rendered behind an `{% if %}` in the action rail — and NO code path
        # ever wrote to it, so the warning it guarded could not appear. Real
        # source-length warnings come from _duration_messages() at the top of
        # this file, which is a different mechanism entirely.
        'active_params': {},
        # Completed Stage-1 generation log. Entries are bounded and
        # per-tab because they live in this state object; private settings
        # snapshots power restore without retaining another copy of audio.
        'render_history': [], '_render_history_next': 1,
        # The two immutable render-comparison
        # slots. Audio lives under the underscored key, so build_context's
        # private-key filter keeps the buffers out of every template, exactly
        # as it does for stage1/stage2/_dry_bytes. The public view-model comes
        # from render_slots_public(). Not a preset field: _PRESET_TOP_LEVEL_KEYS
        # in ui_routes is an allowlist and these keys are not on it.
        '_render_slots': _default_render_slots(),
        'slot_audition': 'a',
        'slot_blind': False,
        'slot_blind_revealed': False,
        '_slot_blind_map': dict(zip(SLOT_BLIND_LABELS, SLOT_KEYS)),
        # Common playback position for the A/B switch: the wall-clock instant
        # the current audition started, and the offset it started FROM. A
        # switch reads them to resume the other slot where this one had got to
        # (ui_routes.slot_audition_buffer).
        '_slot_play_started': None,
        '_slot_play_offset': 0.0,
        'engine': {
            # Default engine mode is 'mseg' (the 2-way envelope editor)
            # because the default state ships at channels=2. When channels
            # flip to 4, set_globals auto-switches mode to 'pad' (the XY
            # pad surface). The legacy 'curve' mode was retired 2026-05-28
            # — its UX overlapped fully with mseg (identical math via
            # _build_mseg) and the user only saw clutter in the engine
            # card.
            # 'direction' (A→B / B→A) removed 2026-06-02 — the morph envelope
            # already inverts direction (draw the alpha curve 1→0), so the
            # selector was redundant. Engine defaults to 'ab' when the key is
            # absent (morph.py self.p.get('direction','ab')).
            'mode': 'mseg',
            # `bias` (engine param `crossfade`) sat here beside `amp` and was
            # DELETED 2026-08-09 on owner instruction — it added a constant
            # offset to the morph envelope, which is a redraw of the envelope.
            # `amp` survives as the output trim.
            'amp': 1.0,
            # curve_nodes is retained ONLY for legacy preset back-compat.
            # When a preset that pre-dates the curve-removal is loaded,
            # _apply_preset_to_state migrates curve_nodes -> mseg.segments
            # if mseg.segments is empty. No UI element consumes this
            # field directly anymore.
            'curve_nodes': [
                {'x': 0.0, 'y': 0.0, 'tension': 0.0},
                {'x': 1.0, 'y': 1.0, 'tension': 0.0},
            ],
            'tension': 0.0, 'pad_x': 0.5, 'pad_y': 0.5,
            'recording': False,
            # XY pad automation. When the user hits ⏺ REC
            # on the pad, the JS records puck positions at RAF rate for
            # `state.length` seconds, downsamples to ~10 Hz, and posts
            # the result as two MSEG envelopes (one per axis). The
            # engine consumes these via morph.py::_morph_4way's existing
            # `xy_automation` + `xy_envelopes` contract (zero engine
            # changes — that path always worked; the v0.99 UI port lost
            # the recording wiring). When `xy_automation` is False the
            # engine falls back to the static `pad_x` / `pad_y` above.
            'xy_automation': False,
            'xy_envelopes': {'x': [], 'y': []},
            # 4-way corner pairing (which two pairs morph first, then between).
            # 'xy' (default): morph A·B and C·D along X, then those two along Y
            # (the natural XY-pad bilinear). 'yx': morph A·C and B·D along Y,
            # then along X. Morphing is non-commutative, so the order changes the
            # result — this is an exposed creative control. (Diagonal A·D+B·C is
            # a deferred option; its XY-axis mapping is not cleanly defined.)
            'xy_pairing': 'xy',
            # 4-way render mode (2026-08-03). 'true4' renders all four
            # corners in ONE simultaneous pass on every engine that has a
            # morph4() (see algorithms.TRUE_4WAY / true_4way_roster(), which
            # are derived — do not spell the roster out here) — no pairing
            # order, no re-vocoded intermediate, and pad corners stay
            # transparent. 'cascade' forces the historical 2x2-way morph of
            # morphs even where the engine could do better: a different
            # SOUND (the engine's character applied twice) and the only mode
            # where per-pass routing and Onset-Align apply. Engines without
            # a morph4 (NMF, GRN, PAR) always cascade, with a warning.
            'xy_render_mode': 'true4',
            # 4-way per-pass routing (owner-approved feature, 2026-07-30).
            # Where a true 4-way sum is not possible, the 3-pass cascade IS
            # the morph — so its routing is an explicit creative control
            # instead of a hidden consequence. Each pass renders with the
            # named engine; 'global' (default) keeps the shared dispatch
            # (single engine or Advanced ▸ Blend mix), which is byte-
            # identical to the pre-routing behaviour. Pass 1/2 are the two
            # first-stage pairs (labels follow xy_pairing: AB·CD or AC·BD);
            # 'final' morphs the two intermediates. Values are engine_keys
            # validated against the live bank on every write.
            'xy_alg_pass1': 'global',
            'xy_alg_pass2': 'global',
            'xy_alg_final': 'global',
            'transient_aware': False,
            'transient_strength': 0.5, 'transient_protect': 10.0,
            # Onset alignment surfaced.
            # Previously a hidden engine default-ON (missing-key True in
            # morph.py) that time-warped B's read position whenever both
            # sources had detectable onsets. Owner decision: default OFF;
            # amount blends warped↔linear read position (1.0 = legacy warp).
            'onset_align': False,
            'onset_align_amount': 1.0,
            # Onset-align timing leader.
            # 2-way: 'a' = the alpha-0 end leads (legacy), 'b' = the alpha-1
            # end leads (its onsets stay put; the other side warps).
            # 4-way: pick 1 corner a–d whose timing leads every pair pass.
            'onset_align_leader': 'a',
            # ('alpha_response', the Lin▸Log knob, lived here and was DELETED
            # 2026-08-09 with `bias` — both reshaped the morph envelope, which
            # the user draws. Old states and presets carrying either key are
            # dropped on restore; nothing reads them.)
            # (The 'blend_phase' key was removed 2026-07-30 —
            # 'coherent' and 'fast' were measured
            # bit-equivalent, so the fork was deleted engine-side and the
            # COHERENT toggle removed. Old states carrying the key are
            # dropped on restore; nothing reads it.)
            # MSEG (multi-segment envelope) — third engine mode.
            # Segments use the same {x, y, tension} schema as curve_nodes
            # so morph.py::_build_mseg() handles audio rendering with
            # zero changes. Interpolation is piecewise with
            # exponential tension (tension=0 == linear; positive bulges
            # the curve upward, negative sags it). Default shape is the
            # 'narrow' preset (0.35→0.65) since 2026-08-18.
            # The previous 0→1 ramp made the
            # out-of-the-box gesture a crossfade IN TIME that spends one
            # instant at the hybrid — the first render never demonstrated
            # the thing the app is for. 'narrow' keeps both sources
            # audible for the whole render; the full sweep is one preset
            # click away ('ramp'). (History: was a triangle peak 0→1→0
            # before the ramp.) loop_enabled is schema-only this round
            # (no audio loop integration yet).
            'mseg': {
                'segments': [
                    {'x': 0.0, 'y': 0.35, 'tension': 0.0},
                    {'x': 1.0, 'y': 0.65, 'tension': 0.0},
                ],
                'loop_enabled': False,
                'loop_start':   1,
            },
        },
        # Wizard step/mode cursor. Server-side because
        # every boosted post re-renders the whole page (a client counter
        # would reset). Per-tab like everything else in this dict.
        'wizard': {'step': 1, 'mode': 'single'},
        'stage1': {
            'ready': False, 'elapsed': 0.0, 'length': 0.0,
            'age': '???', 'output_waveform': [],
            'peak': 0.0, 'rms': 0.0, 'dc': 0.0, 'clipped': 0, 'limited': 0,
            '_audio_bytes': None, '_render_time': None, '_warnings': [],
            '_history_id': None,
            # The outcome of the last Stage-1
            # ATTEMPT, which is not the same fact as `ready` (a refused render
            # leaves the previous success's ready=True standing). None until
            # the first attempt; every exit path of render_stage_1 sets it.
            '_outcome': None,
        },
        'fx': {
            'chain': _default_fx_chain(),
            # Stage-2-wide tail padding (seconds, clamped [0, 10]).
            # 0.0 keeps the exact current output length; a non-zero tail lets
            # reverb/delay ring past the Stage-1 boundary.
            'tail_seconds': 0.0,
            # Owner 2026-07-25 — chain starts empty, so nothing is enabled
            # and no pane is open. `active` is set when a slot is added or
            # restored (see _chain_redirect / add_fx).
            'active': '', 'enabled_count': 0,
            'stage1_stale': False,
            # Close-out chip 2026-08-11 — the seed used to hardcode
            # {'cmp thr': '−18 dB', 'cmp ratio': '4:1'}, a leftover from
            # when the chain shipped with a live compressor. The chain now
            # starts empty (owner 2026-07-25, above), so a fresh tab's rail
            # was describing an effect that did not exist, and nothing
            # recomputed it before the first mutation. The truthful summary
            # of an empty chain is no summary.
            'summary': {},
            '_slot_counter': {'compressor': 1, 'filter': 1, 'saturation': 1,
                              'reverb': 1, 'tapedelay': 1, 'subharmonic': 1},
            # Effects-stage modulation matrix.
            # Same route shape as s['modmatrix'] but its targets are the FX
            # params (filter_cutoff / sat_drive / comp_*). Consumed by
            # render_stage_2 at Stage-2 time (no frozen Stage-1 snapshot),
            # which also fixes the old "edit a route, re-render only Stage 2,
            # get stale modulation" footgun.
            'modmatrix': {'routes': []},
            # The effects source card defines the Stage-2 INPUT.
            # `select` chooses where it comes from: 'morph' (the Stage-1
            # output, default), a raw source 'A'..'D', or 'fx' (the previous
            # FX output — the feedback path that closes the iterative chain).
            # An external drag-drop OVERRIDES the selector (replaces the
            # input, like a main-page source card); the raw override bytes
            # live at the private top-level key '_fx_source_bytes' (not in
            # s['fx'], which is passed wholesale to templates), and
            # `filename` here is the public override indicator. The card's
            # amplitude envelope is exposed to the FX matrix as 'SRC'.
            'source': {
                'select': 'morph',
                'filename': '',        # truthy ⇒ an external clip overrides
                'waveform': [],
                'populated': False,
            },
        },
        'stage2': {
            'ready': False, 'output_waveform': [], 'length': 0.0,
            'peak': 0.0, 'rms': 0.0, 'limited': 0, '_audio_bytes': None,
            # The dry side of the audition crossfade: the buffer
            # THIS render fed to the chain, cached so export does not have to
            # re-resolve a selector that may have moved since. Underscored, so
            # build_context's private-key filter keeps it out of templates.
            '_dry_bytes': None,
            # See stage1['_outcome']. Stage 2
            # keeps its OWN, because the two stages fail independently and a
            # Stage-2 refusal must not overwrite a true "Stage 1 done in 2.1 s".
            '_outcome': None,
        },
        # The Stage-2 playback ADSR is CUT,
        # state key and all. An earlier change had already neutralised it
        # (all four times to 0.0, so generate_adsr short-circuited to np.ones
        # and a dry Stage 2 was bit-identical passthrough); what remained was
        # a second envelope UI whose job a source card already does, on an
        # input the user can route back through a source card. Removing the
        # key rather than hiding the control is deliberate: a restorable
        # envelope with no control anywhere would multiply the audio with
        # nothing on screen to explain it.
        # ⚠ This is NOT the FX matrix's 'SRC' source — that is
        # compute_envelope() of the resolved Stage-2 INPUT, taken before this
        # ADSR ever ran. SRC is unaffected and stays in the source list.
        # The audition crossfade. 1.0 = fully wet, which is
        # exactly what Stage 2 wrote before this existed, so the default
        # changes no export and no playback.
        'output_wet': 1.0,
        # WHICH output the one card draws.
        # 'auto' means "the latest thing rendered", which is what the card
        # did unconditionally before: once Stage 2 existed there was no way
        # back to the morph waveform, and that is what the owner reported as
        # "the waveform not reverting". 'stage1' / 'stage2' pin it manually.
        # A fresh Stage-2 render resets to 'auto' so the card always shows
        # what you just made without stranding a pin nobody remembers setting.
        'output_view': 'auto',
        'device': {'playing': None},
    }

# Per-tab state. Replaces the previous module-level
# singleton (`_state = _make_default_state()`) with a dict keyed by
# tab_id, so multiple browser tabs no longer clobber each other's
# sources, FX chains, presets, etc. The flask.g.tab_id binding is
# set by the @app.before_request hook in transmutation.py; if no
# tab_id is in scope (e.g. unit tests calling get_state() outside
# a request context), we fall back to a stable sentinel so the
# code path stays a singleton in tests.
_LEGACY_TAB_ID = '__legacy_singleton__'
_states: dict = {}  # tab_id -> state dict
# App-wide (not per-tab) UI settings. Theme is a whole-app
# concern: one value, all tabs, flipped by /set/theme. In-memory for now
# (restart → default light); the client also flips data-theme instantly
# before persisting, so the toggle never waits on the server.
# The default is 'auto', not 'light'.
# base.html resolves it to light/dark from prefers-color-scheme before
# first paint, so a user whose OS is in dark mode no longer gets the light
# palette on launch. The theme toggle writes 'light' or 'dark', which is an
# explicit choice and stops tracking the OS.
def _load_app_settings():
    """The theme now PERSISTS.

    `settings.json` (per-machine, gitignored) has existed since the
    render-time EMA shipped; the theme simply never used it, so every
    restart silently reverted an explicit choice to 'auto'. The control had
    always claimed to be a preference and had never been one.

    Best-effort by design, exactly like every other reader of this file:
    load_settings() never raises and returns fresh defaults for an absent,
    unreadable or wrong-schema file, so a bad settings.json costs the user
    their theme and nothing else.

    2026-08-14 — two more persisted preferences join the theme, both read the
    same way (absent / wrong type → the documented default, never a raise):

      • `auto_trim_silence` — owner: togglable, **default False**. When on, a
        freshly loaded source gets `trim_start` / `trim_end` written from
        `engine.auto_trim`; the audio is never touched.
      • `length_default` — 'shortest' (today's behaviour, the default) or
        'longest'. `_autoset_length` reads it. 'longest' wraps the shorter
        sources by enabling their ping-pong, so it is only coherent alongside
        the loop_mode work in morph.py; see `_autoset_length`.
    """
    try:
        from engine import app_settings
        stored_all = app_settings.load_settings() or {}
    except Exception:
        stored_all = {}
    stored = stored_all.get('theme')
    length_default = stored_all.get('length_default')
    # Pre-morph denoise (owner request 2026-08-16). App-level, not per-source
    # and not per-preset: it describes the user's MATERIAL, not the patch, so
    # it lives beside theme and auto-trim rather than in the render state.
    # Default OFF — it changes what every engine analyses, so it must be an
    # explicit choice, never something a user discovers after the fact.
    from engine import denoise as _dn
    _dn_method = stored_all.get('denoise_method')
    return {
        'theme': stored if stored in ('light', 'dark', 'auto') else 'auto',
        'denoise_enabled': bool(stored_all.get('denoise_enabled', False)),
        'denoise_method': (_dn_method if _dn_method in _dn.METHODS
                           else _dn.DEFAULT_METHOD),
        'auto_trim_silence': bool(stored_all.get('auto_trim_silence', False)),
        'length_default': (length_default
                           if length_default in ('shortest', 'longest')
                           else 'shortest'),
    }


_APP_SETTINGS = _load_app_settings()
# Optional soft cap to prevent unbounded memory growth in the rare
# case of long sessions accumulating many abandoned tabs. LRU-style
# eviction in the lazy-sweep path of get_state().
_TAB_STATE_LRU_CAP = 50
RENDER_HISTORY_LIMIT = 20

# ── Render comparison slots ──────────
# `record_render_history` stores settings and explicitly no audio, so
# `restore_render_history` brings back the SETTINGS of an earlier render while
# the audio that render produced is already gone. For an instrument whose
# selection criterion is sound, there was no way to hear old against new.
#
# Two immutable slots fix that. They are NOT a second history: history stays
# settings-only (its own note says "Audio is not duplicated", and retaining
# audio for the last N rows would multiply per-tab memory by N across refused
# and aborted attempts as well, and would need its own eviction rules on top of
# the 20-row cap). A slot is filled by one explicit user action, holds exactly
# one buffer, and is replaced or cleared only by another explicit action.
#
# ⚠ DECISION (2026-09-07): only the CURRENT render can be held. A history row
# cannot be held into a slot because its audio was never retained — the row's
# own control says "settings only" and this module does not make that untrue
# behind the label. The output card carries the HOLD controls, so what you hold
# is always what you were just listening to.
SLOT_KEYS = ('a', 'b')
# The switching ramp, in milliseconds. Within the 5–10 ms range, 8 ms is
# long enough to kill the step discontinuity at the splice and short enough
# that the switch still reads as instantaneous.
SLOT_RAMP_MS = 8.0
# Below this the RMS measurement is not a level, it is a floor artefact, and
# matching against it would apply an enormous attenuation to the other slot.
SLOT_GAIN_FLOOR_DB = -90.0
# Blind labels. X/Y rather than 1/2 so they cannot be read as an ordering.
SLOT_BLIND_LABELS = ('X', 'Y')


def _default_render_slots():
    return {k: None for k in SLOT_KEYS}


def _slot_key(which):
    """Normalise a slot identifier, or None when it names no slot."""
    key = str(which or '').strip().lower()
    return key if key in SLOT_KEYS else None


def hold_render_slot(s, which, audio_bytes, *, settings, duration,
                     peak, rms, label='', stage=1):
    """Put one rendered buffer into slot A or B. Returns True when held.

    `audio_bytes` is the raw WAV bytes of the render — the whole point of the
    slot, and the thing history deliberately does not keep. `settings` reuses
    the history entry's `_settings` snapshot shape so a slot can describe what
    made it in exactly the words the generation log uses.

    The slot is IMMUTABLE in the sense that matters here: nothing but another
    hold on the same letter, or an explicit clear, ever changes it. Re-renders
    do not touch it, as verified by `SlotSurvivesReRender` in
    tests/test_render_slots_2026_09_07.py.
    """
    key = _slot_key(which)
    if key is None or not audio_bytes:
        return False
    slots = s.setdefault('_render_slots', _default_render_slots())
    slots[key] = {
        'key': key,
        'label': str(label or ''),
        'stage': int(stage),
        '_audio_bytes': bytes(audio_bytes),  # raw bytes · NOT passed to templates
        'settings': copy.deepcopy(settings) if isinstance(settings, dict) else {},
        'duration': round(float(duration), 3),
        'peak': round(float(peak), 1),
        'rms': round(float(rms), 1),
        # Full precision, for the audition gain. `rms` above is the rounded
        # DISPLAY figure and matching on it would quantise the gain to 0.1 dB.
        'rms_db': float(rms),
        'held_at': time.time(),
    }
    return True


def clear_render_slot(s, which):
    """Empty one slot. The only way a held buffer is ever discarded."""
    key = _slot_key(which)
    if key is None:
        return False
    slots = s.setdefault('_render_slots', _default_render_slots())
    had = slots.get(key) is not None
    slots[key] = None
    if had and s.get('slot_audition') == key:
        # Auditioning an empty slot is a control pointing at nothing. Fall
        # back to the other slot when it still holds something.
        other = 'b' if key == 'a' else 'a'
        s['slot_audition'] = other if slots.get(other) else key
    return had


def render_slot(s, which):
    key = _slot_key(which)
    if key is None:
        return None
    return (s.get('_render_slots') or {}).get(key)


def set_slot_audition(s, which):
    """Select which slot the audition control is playing. Preference only."""
    key = _slot_key(which)
    if key is None:
        return False
    s['slot_audition'] = key
    return True


def set_slot_blind(s, on):
    """Turn blind comparison on or off.

    Turning it ON assigns the X/Y labels randomly and clears any previous
    reveal. The assignment lives in state, not in the page, so a reload cannot
    re-roll it and the reveal is a real state change a test can assert — a
    client-side shuffle would be neither.
    """
    import random
    on = bool(on)
    s['slot_blind'] = on
    s['slot_blind_revealed'] = False
    if on:
        order = list(SLOT_KEYS)
        random.shuffle(order)
        s['_slot_blind_map'] = dict(zip(SLOT_BLIND_LABELS, order))
    else:
        s['_slot_blind_map'] = dict(zip(SLOT_BLIND_LABELS, SLOT_KEYS))
    return on


def reveal_render_slots(s):
    """Show which blind label is which slot. A state change, not a CSS trick."""
    if not s.get('slot_blind'):
        return False
    s['slot_blind_revealed'] = True
    return True


def slot_display_label(s, which):
    """What the UI calls this slot right now: 'A'/'B', or its blind letter."""
    key = _slot_key(which)
    if key is None:
        return ''
    if not s.get('slot_blind') or s.get('slot_blind_revealed'):
        return key.upper()
    mapping = s.get('_slot_blind_map') or dict(zip(SLOT_BLIND_LABELS, SLOT_KEYS))
    for blind_label, slot_key in mapping.items():
        if slot_key == key:
            return blind_label
    return key.upper()


def render_slot_audition_gains(s):
    """Audition gain in dB per slot: match RMS by ATTENUATING the louder one.

    Returns {'a': dB, 'b': dB}, one of which is always 0.0 and neither of which
    is ever positive — a comparison must not be won by being boosted, and an
    attenuation cannot clip. Both are 0.0 unless BOTH slots are filled and both
    measure above the floor, because there is nothing to match otherwise.

    ⚠ AUDITION ONLY. Nothing here reaches the render, the export or the source
    levels; the audition routes are the only readers.

    RMS, not LUFS: `engine.prematch.analyze_loudness` is the only loudness
    helper in the tree and it returns a full-rate time-varying envelope for
    dynamics conform, not one integrated figure, so there is nothing there to
    match two whole renders on.
    """
    gains = {k: 0.0 for k in SLOT_KEYS}
    slots = s.get('_render_slots') or {}
    levels = {}
    for key in SLOT_KEYS:
        slot = slots.get(key)
        if not slot:
            return gains
        level = float(slot.get('rms_db', slot.get('rms', 0.0)) or 0.0)
        if not np.isfinite(level) or level <= SLOT_GAIN_FLOOR_DB:
            return gains
        levels[key] = level
    quieter = min(levels, key=levels.get)
    louder = 'b' if quieter == 'a' else 'a'
    gains[louder] = round(levels[quieter] - levels[louder], 2)
    return gains


def render_slots_public(s):
    """Template view-model for the two slots. Never carries audio.

    Same discipline as `_audio_bytes` everywhere else in this module: the raw
    buffer stays behind an underscored key and only derived facts cross into
    Jinja.
    """
    slots = s.get('_render_slots') or {}
    gains = render_slot_audition_gains(s)
    filled = [k for k in SLOT_KEYS if slots.get(k)]
    out = {
        'audition': s.get('slot_audition', 'a'),
        'blind': bool(s.get('slot_blind')),
        'revealed': bool(s.get('slot_blind_revealed')),
        'comparable': len(filled) == 2,
        'ramp_ms': SLOT_RAMP_MS,
        'slots': [],
    }
    for key in SLOT_KEYS:
        slot = slots.get(key)
        row = {
            'key': key,
            'display': slot_display_label(s, key),
            'filled': bool(slot),
            'gain_db': gains[key],
        }
        if slot:
            row.update({
                'label': slot.get('label', ''),
                'stage': slot.get('stage', 1),
                'duration': slot.get('duration', 0.0),
                'peak': slot.get('peak', 0.0),
                'rms': slot.get('rms', 0.0),
            })
        out['slots'].append(row)
    return out

# The warning channel had no display surface, so
# a refused render read as "nothing happened". Two surfaces carry it now: the
# fixed-height status line on the output card (short) and the generation log
# (full text). BOTH derive their short form from this one helper, so the card
# and the log cannot disagree about what happened.
#
# The messages are written head-first on purpose — "Stage 2 render needs a
# morph: MORPH ▸ FX is selected but…" — so the first clause already IS the
# headline. The card's CSS ellipsis is the real width guarantee; the character
# cap is politeness, sized to the 320px column's ~47 mono chars at --fs-meta
# minus the ⚠ and its space.
RENDER_OUTCOME_HEADLINE_MAX = 40
_HEADLINE_SEPARATORS = (': ', ' — ', '. ')


def render_outcome_headline(message):
    """The first clause of a render message, for the card's fixed-width slot."""
    text = ' '.join(str(message or '').split())
    if not text:
        return ''
    cut = len(text)
    for sep in _HEADLINE_SEPARATORS:
        found = text.find(sep)
        if found > 0:
            cut = min(cut, found)
    head = text[:cut].rstrip(' .:—')
    if len(head) > RENDER_OUTCOME_HEADLINE_MAX:
        head = head[:RENDER_OUTCOME_HEADLINE_MAX - 1].rstrip() + '…'
    return head


def render_outcome(kind, message):
    """One outcome record: `kind` in ('ok', 'refused', 'aborted', 'failed')."""
    text = ' '.join(str(message or '').split())
    return {'kind': str(kind), 'text': text,
            'headline': render_outcome_headline(text)}


def _resolve_tab_id():
    """Return the active tab_id from flask.g if available, else the
    legacy-singleton sentinel. Wrapped in try/except so callers
    OUTSIDE a Flask request context (tests, repl, scripts) still
    get a usable state."""
    try:
        from flask import g
        # `has_app_context()` is the right gate but `g.get()` would
        # raise if no context; attr-access via getattr defaults
        # cleanly. Both paths converge on the sentinel.
        tab = getattr(g, 'tab_id', None)
        if tab:
            return tab
    except Exception:
        pass
    return _LEGACY_TAB_ID


def get_state(tab_id=None):
    """Return the state dict for the given tab_id, creating it on
    first access. With no arg, resolves from flask.g.tab_id (set by
    the before_request hook) with a sentinel fallback for tests.

    Hot path: dict lookup + lock-guarded creation. Existing callers
    pass no arg and continue to work — the indirection is invisible."""
    if tab_id is None:
        tab_id = _resolve_tab_id()
    # Fast path: state already exists.
    s = _states.get(tab_id)
    if s is not None:
        return s
    # Slow path: create. Hold the lock for the create + LRU sweep so
    # two simultaneous first-touches from the same tab don't race.
    with _lock:
        s = _states.get(tab_id)
        if s is not None:
            return s
        # LRU sweep: if we're at cap, drop one entry (insertion order
        # in dicts since Python 3.7 is stable, so popitem(last=False)
        # via next(iter) gives us the oldest).
        if len(_states) >= _TAB_STATE_LRU_CAP:
            oldest = next(iter(_states))
            _states.pop(oldest, None)
        s = _make_default_state()
        _states[tab_id] = s
    return s


def reset(tab_id=None):
    """Reset state. With no arg + no flask.g, clears ALL tabs (used
    by tests). With an explicit tab_id, clears only that tab. With
    no arg but flask.g.tab_id set, clears the current tab only."""
    with _lock:
        if tab_id is None:
            # Resolve via flask.g; fall through to clear-all if no
            # context.
            try:
                from flask import g
                tab_id = getattr(g, 'tab_id', None)
            except Exception:
                tab_id = None
        if tab_id is None:
            _states.clear()
        else:
            _states.pop(tab_id, None)


_HISTORY_ENGINE_KEYS = (
    'mode', 'amp', 'mseg', 'pad_x', 'pad_y', 'xy_pairing',
    'xy_automation', 'xy_envelopes',
    # True-4-way vs 2x2-way cascade (2026-08-03) — the two render as
    # different sounds, so a history row must restore the one it used.
    'xy_render_mode',
    # Per-pass 4-way routing (2026-07-30) — restoring a history row must
    # bring back the route that produced it.
    'xy_alg_pass1', 'xy_alg_pass2', 'xy_alg_final',
)


def _history_alpha_source(s):
    """Human fingerprint for the control source that drove morph position."""
    channels = int(s.get('channels', 2) or 2)
    routes = list((s.get('modmatrix') or {}).get('routes') or [])
    if channels == 4:
        automated = bool((s.get('engine') or {}).get('xy_automation'))
        label = 'XY automation' if automated else 'XY pad'
        targets = {'xy_x', 'xy_y'}
    else:
        label = 'MSEG'
        targets = {'morph_alpha'}
    sources = []
    for route in routes:
        if route.get('target') not in targets:
            continue
        try:
            if abs(float(route.get('amount', 0.0))) <= 1e-12:
                continue
        except (TypeError, ValueError):
            continue
        source = str(route.get('source') or '').upper()
        if source and source not in sources:
            sources.append(source)
    return f"{label} + {'/'.join(sources)} mod" if sources else label


def _history_settings(s):
    """Settings-only snapshot for one generation; deliberately no audio."""
    return {
        # 2026-08-06: was a literal 2048 — a THIRD default, disagreeing with
        # both _make_default_state and the estimator's fallback. A state dict
        # missing 'fft' would have been LOGGED at 2048 while being rendered on
        # whatever grid the engine actually used, so the generation log's
        # fingerprint could name a grid that never ran.
        'fft': int(s.get('fft', DEFAULT_FFT)),
        'overlap': int(s.get('overlap', DEFAULT_OVERLAP)),
        'length': float(s.get('length', 1.0)),
        'channels': int(s.get('channels', 2)),
        'morph_algorithm': s.get('morph_algorithm'),
        'algorithms': copy.deepcopy(s.get('algorithms') or []),
        'engine': {
            key: copy.deepcopy((s.get('engine') or {}).get(key))
            for key in _HISTORY_ENGINE_KEYS
            if key in (s.get('engine') or {})
        },
    }


def detail_ladder():
    """The wizard's DETAIL rungs: [(label, fft, overlap), ...].

    ⚠ REBUILT 2026-08-06. It was the literal
    `[('Draft', 2048, 2), ('Balanced', 16384, 4), ('High', 32768, 8)]` — a
    ladder that climbed the FFT axis, on the assumption that a bigger window
    is a better render. In a MORPH it is the opposite. Magnitude
    interpolation happens per frame, so the window length is the smearing:
    at 32768 ("High") every frame averages the two sources over 743 ms and
    no finer temporal identity survives. `peak_locked_phase` degrades the
    same way, because two partials detuned by dF decorrelate by dF x T
    across one window. The old "High" was the worst-sounding rung on the
    ladder for most material, and the old "Draft" (2048/2) was the only one
    with a short window but had the WORST overlap.

    The control's own copy always described the right axis — "how finely the
    morph is computed" is the hop, not the window — so this makes the
    implementation agree with the label instead of rewriting the label.

    So DETAIL varies OVERLAP and holds FFT at the default:

      * overlap is the quality/time axis. The morph invents magnitudes
        neither source had, which makes each frame inconsistent; overlapping
        estimates average that artefact away. Cost is very close to linear in
        it (measured 1.90x / 3.60x at 8x / 16x), so the rungs are an honest
        1x / 2x / 4x.
      * fft is a CHARACTER axis, not a quality one. Holding it means picking
        "High" does not hand the user a differently-voiced morph, which is
        what the old ladder did.

    Derived from DEFAULT_FFT / DEFAULT_OVERLAP and snapped to LEGAL_OVERLAP,
    so the ladder follows the default rather than restating it — the same
    reason `true_4way_roster` below is computed. The window is shifted rather
    than clamped when the default sits at an end of the legal ladder, so no
    two rungs can ever collapse onto the same pair (which would light two
    chips at once, or none).
    """
    legal = sorted(LEGAL_OVERLAP)
    try:
        i = legal.index(int(DEFAULT_OVERLAP))
    except ValueError:
        i = min(range(len(legal)),
                key=lambda k: abs(legal[k] - int(DEFAULT_OVERLAP)))
    # Keep a 3-wide window inside the ladder, sliding off either end.
    i = max(1, min(len(legal) - 2, i))
    return [('Draft',    int(DEFAULT_FFT), legal[i - 1]),
            ('Balanced', int(DEFAULT_FFT), legal[i]),
            ('High',     int(DEFAULT_FFT), legal[i + 1])]


def true_4way_roster(sep=', ', last=' and '):
    """The TRUE-4-WAY engines as UI CODES, joined into a readable clause
    ("<CODE>, <CODE> and <CODE>").

    No example roster is written here on purpose: the whole point is that
    the list lives in ONE derived place, and an illustrative literal in a
    docstring is still a literal that can go stale. (It also tripped this
    module's own drift test because grep-style assertions
    can match prose too.)

    The roster was restated as prose in
    the morph.py fallback warning and the 4-WAY tooltip — the exact
    literal-drift trap `algorithms.TRUE_4WAY` was DERIVED to kill. Five
    retired engines once rendered as blank picker chips for three commits
    because a hand-written list outlived the registry; a hand-written list
    that outlives `morph4` would tell a user an engine does something it does
    not.

    Derived twice over: which engines have a morph4 comes from the registry,
    and engine_key -> CODE comes from the shipped bank, so neither half can
    drift. Order follows `_ALGORITHM_DEFS` (the order the picker shows), not
    the frozenset's arbitrary iteration order, so the sentence is stable.
    """
    from engine.algorithms import TRUE_4WAY
    codes = [a['code'] for a in _ALGORITHM_DEFS
             if a['engine_key'] in TRUE_4WAY]
    if not codes:
        return 'no engines'
    if len(codes) == 1:
        return codes[0]
    return sep.join(codes[:-1]) + last + codes[-1]


def live_algorithms(s):
    """Every algorithm the user has actually turned up. ONE definition of
    "active", shared by resolve_active_engine and the render guard, so the
    picker and the refusal can never disagree about whether anything is on."""
    return [a for a in (s.get('algorithms') or [])
            if _as_float(a.get('mix'), 0.0) > 0.0]


def resolve_active_engine(s):
    """THE answer to "which engine is running". Returns (code, engine_key).

    There were TWO sources of
    truth: `state.morph_algorithm` drove the picker, its param cells and the
    wizard cards, while `max(mix)` drove the engine — and nothing kept them in
    sync. Both failures are the same defect seen from different sides, so both are
    fixed by everything reading ONE implementation. When two
    things must agree, make them read one implementation and enforce it with a
    test, not a comment.

    MIX-FIRST, deliberately. Whenever any algorithm has mix > 0 this returns
    exactly what `_build_morph_params` already computed, so **no render that
    works today changes**. Since the blend mixer's removal (2026-08-01) at
    most one engine can be audible, so mix-first and the recorded pick can
    only disagree while a legacy preset is mid-restore — `_collapse_alg_mix`
    closes that window by writing this function's own answer back to the
    bank. `mode` is no longer a mere fallback label: it is what the engine
    dispatches on.

    WITH EVERY MIX AT 0.00 THERE IS NO RENDER. Owner decision 2026-07-28:
    `render_stage_1` refuses with "No algorithms active" rather than picking
    something, which is the right call — the old code fell through to a
    LITERAL 'stft' while the picker showed the user's pick, so the render,
    the picker and the generation log disagreed three ways, and quietly
    substituting the pick instead would still have been a substitution.

    The fallback to the recorded pick therefore exists for DISPLAY, not for
    dispatch: the picker still has to highlight something, and it should
    highlight what the user chose. Keeping it also keeps the invariant total
    — `_build_morph_params` never has to answer "none" — so the picker and
    the params it would build cannot drift even in the state that refuses.
    See `live_algorithms`, which is the predicate the refusal reads.

    Fresh state ships morph_algorithm='STFT' with STFT mix=1.0, so the two rules
    already agree on a new session and the default highlight is unchanged.
    """
    bank = s.get('algorithms') or []
    by_code = {a.get('code'): a for a in bank}

    live = live_algorithms(s)
    if live:
        best = max(live, key=lambda a: _as_float(a.get('mix'), 0.0))
        return str(best.get('code') or 'STFT'), str(best.get('engine_key') or 'stft')

    picked = by_code.get(s.get('morph_algorithm'))
    if picked is not None:
        return (str(picked.get('code') or 'STFT'),
                str(picked.get('engine_key') or 'stft'))

    if bank:
        return str(bank[0].get('code') or 'STFT'), str(bank[0].get('engine_key') or 'stft')
    return 'STFT', 'stft'


def _as_float(value, default):
    """Belt-and-braces, not a claim that this is reachable: every writer of
    `mix` already coerces (`_set_alg_mix` casts, preset restore runs
    `_finite`). Kept because resolve_active_engine runs on every page render
    via build_context, where raising would cost a blank page rather than one
    bad number. `_build_morph_params`' own alg_mix comprehension is NOT
    hardened this way — see the scoped test."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def four_way_route(s):
    """The 4-way per-pass routing as ('pass1','pass2','final') engine_keys
    ('global' preserved), or None when it cannot affect the render — 2-way,
    or every pass at 'global'. ONE predicate for the history label, the
    params builder's disclosure and any future display, so the log cannot
    disagree with the engine about whether routing was in effect."""
    if int(s.get('channels', 2) or 2) < 4:
        return None
    eng = s.get('engine') or {}
    route = tuple(str(eng.get(k, 'global') or 'global').lower()
                  for k in ('xy_alg_pass1', 'xy_alg_pass2', 'xy_alg_final'))
    return route if any(r != 'global' for r in route) else None


def record_render_history(s, duration, peak, rms, warnings):
    """Append one completed Stage-1 render and return its monotonic ordinal.

    `warnings` takes the warning LIST (preferred — the log then carries the
    TEXT) or a bare count. The
    int form is kept because the existing tests pass one and only assert the
    count; passing a list is strictly more information, never less.
    """
    listed = isinstance(warnings, (list, tuple))
    warning_texts = [' '.join(str(w).split()) for w in warnings] if listed else []
    warning_count = len(warning_texts) if listed else max(0, int(warnings))
    ordinal = max(1, int(s.get('_render_history_next', 1) or 1))
    active = []
    for algorithm_row in (s.get('algorithms') or []):
        try:
            is_active = float(algorithm_row.get('mix', 0.0) or 0.0) > 0.0
        except (TypeError, ValueError):
            is_active = False
        if is_active:
            active.append(str(algorithm_row.get('code') or 'STFT'))
    # The log used to fall back to `morph_algorithm`
    # raw, which is how a render that actually ran STFT got written into the
    # generation log as "TRN · FFT 16384 · 4× · 2.0s". The fallback now names
    # the engine that will really run, from the same resolver the renderer and
    # the picker read. A genuine multi-engine blend still logs 'A+B'.
    algorithm = '+'.join(active) or resolve_active_engine(s)[0]
    # Per-pass 4-way routing (2026-07-30): a routed render did NOT run one
    # engine, and logging the global pick would repeat the same
    # defect all over again. Label the route pass-by-pass; 'GLB' marks a
    # pass still on the shared dispatch (whose engine the plain label
    # already names).
    route = four_way_route(s)
    if route:
        codes = {a.get('engine_key'): str(a.get('code') or '?')
                 for a in (s.get('algorithms') or [])}
        algorithm = '·'.join(
            ('GLB' if ek == 'global' else codes.get(ek, ek.upper()[:3]))
            for ek in route[:2]
        ) + '▸' + ('GLB' if route[2] == 'global'
                   else codes.get(route[2], route[2].upper()[:3]))
    alpha_source = _history_alpha_source(s)
    fft = int(s.get('fft', DEFAULT_FFT))   # was a literal 2048 — see _history_settings
    overlap = int(s.get('overlap', DEFAULT_OVERLAP))
    length = float(s.get('length', 1.0))
    entry = {
        'id': ordinal,
        # The log holds refused and failed
        # attempts now as well as completed ones, so every row says which it
        # is rather than the template inferring it from which keys exist.
        'outcome': 'ok',
        'stage': 1,
        'algorithm': algorithm,
        'fft': fft,
        'overlap': overlap,
        'length': length,
        'alpha_source': alpha_source,
        'fingerprint': (f'{algorithm} · FFT {fft} · {overlap}× · '
                        f'{length:.1f}s · {alpha_source}'),
        'duration': round(float(duration), 3),
        'peak': round(float(peak), 1),
        'rms': round(float(rms), 1),
        'warnings': warning_count,
        'warning_texts': warning_texts,
        '_settings': _history_settings(s),
    }
    history = list(s.get('render_history') or [])
    history.append(entry)
    s['render_history'] = history[-RENDER_HISTORY_LIMIT:]
    s['_render_history_next'] = ordinal + 1
    s['stage1']['_history_id'] = ordinal
    return ordinal


def record_render_failure(s, stage, message, kind='refused'):
    """Append one REFUSED / ABORTED / FAILED render attempt to the log.

    Rows were only ever written on SUCCESS, so a
    render that refused or crashed left no trace on any surface — the log's
    newest row described the render BEFORE it, which is the reading "nothing
    happened" comes from. A refused generation is still a generation attempt
    and it gets a row.

    Consecutive identical refusals COALESCE into one row carrying a repeat
    count. Without that, clicking RENDER FX four times with no morph rendered
    would evict four real renders from the 20-row log — the fix for one way of
    losing information would have introduced another.
    """
    stage = int(stage)
    text = ' '.join(str(message or '').split())
    if not text:
        return None
    history = list(s.get('render_history') or [])
    if history:
        last = history[-1]
        if (last.get('outcome') == kind and int(last.get('stage') or 0) == stage
                and last.get('detail') == text):
            last['repeats'] = int(last.get('repeats') or 1) + 1
            s['render_history'] = history
            return last.get('id')
    ordinal = max(1, int(s.get('_render_history_next', 1) or 1))
    headline = render_outcome_headline(text)
    entry = {
        'id': ordinal,
        'outcome': kind,
        'stage': stage,
        # The headline IS the fingerprint of a refused attempt: there is no
        # engine, no FFT and no length, because nothing ran. The row's kind
        # badge and its `stage N` meta carry the rest, so putting "Stage 2
        # refused" in here as well would print it twice on one row.
        'fingerprint': headline,
        'headline': headline,
        'detail': text,
        'repeats': 1,
        # A failed attempt carries no measurements and no restorable settings:
        # `_settings` is deliberately absent, which is what stops the template
        # offering RESTORE SETTINGS on a row that has none (and what makes
        # restore_render_history refuse the ordinal if one is posted anyway).
        'warnings': 1,
        'warning_texts': [text],
    }
    history.append(entry)
    s['render_history'] = history[-RENDER_HISTORY_LIMIT:]
    s['_render_history_next'] = ordinal + 1
    return ordinal


def restore_render_history(s, ordinal):
    """Restore one row's settings fingerprint. Audio/history stay untouched."""
    entry = next((item for item in (s.get('render_history') or [])
                  if item.get('id') == ordinal), None)
    settings = (entry or {}).get('_settings')
    if not isinstance(settings, dict):
        return False
    for key in ('fft', 'overlap', 'length', 'channels',
                'morph_algorithm'):
        if key in settings:
            s[key] = copy.deepcopy(settings[key])
    if isinstance(settings.get('algorithms'), list):
        # This used to be a wholesale replace, which
        # DELETED any algorithm the saved entry had never heard of: restore a
        # row logged before PARTIAL was registered and the bank came back with
        # 14 entries, so the picker, `resolve_active_engine` and the Advanced
        # mixer all lost it until the tab was reset. It bites every future
        # algorithm, not just this one.
        #
        # Merge by code instead: saved entries win for algorithms they carry,
        # and the live bank supplies anything they do not. Order follows the
        # LIVE bank (_ALGORITHM_DEFS order), not the saved list, so a restore
        # cannot reorder the picker either.
        saved = {a.get('code'): a for a in settings['algorithms']
                 if isinstance(a, dict)}
        s['algorithms'] = [
            copy.deepcopy(saved[a['code']]) if a.get('code') in saved
            else copy.deepcopy(a)
            for a in s.get('algorithms') or []
        ]
    engine = settings.get('engine')
    if isinstance(engine, dict):
        for key in _HISTORY_ENGINE_KEYS:
            if key in engine:
                s['engine'][key] = copy.deepcopy(engine[key])
    s['fx']['stage1_stale'] = True
    return True


def adsr_envelope_bars(adsr, n=96, duration=1.0):
    """Sample the ADSR envelope into `n` bars spanning `duration` seconds.

    Pro-audio tools represent the envelope visually inside the
    waveform itself (Reaper, Bitwig, etc.) rather than only as a
    separate overlay curve. We compute the envelope shape at `n`
    points spanning the full source playback (attack → decay →
    sustain → release → tail), then multiply per-bar amplitudes by
    this shape in the template.

    `duration` is the source's actual playback duration in seconds (or
    the global render length if no audio is loaded). The time-valued
    ADSR params (atk, dcy, rel) are normalised by it before being
    passed to generate_adsr so that, e.g., a 2 s attack on a 12 s
    source occupies 2/12 ≈ 16% of the bars instead of 100%.
    `sustain` is an amplitude level (0..1) and is NOT normalised.

    Returns list[float] of length `n`, values in [0, 1]. If the
    normalised attack+decay+release exceeds 1.0, the envelope clips
    visibly — intentional (pro-tool philosophy: show the truth)."""
    try:
        from engine.adsr import generate_adsr
        dur = max(float(duration), 0.01)
        env = generate_adsr(
            n_samples=int(n),
            sr=int(n),  # 1 bar = 1 normalised-second (params pre-scaled below)
            attack=float(adsr.get('atk', 0.0) or 0.0) / dur,
            decay=float(adsr.get('dcy', 0.0) or 0.0) / dur,
            sustain=float(adsr.get('sus', 1.0) or 1.0),
            release=float(adsr.get('rel', 0.0) or 0.0) / dur,
            attack_tension=float(adsr.get('a_tn', 0.0) or 0.0),
            release_tension=float(adsr.get('r_tn', 0.0) or 0.0),
        )
        # generate_adsr returns a 1-D array in [0, 1]; convert to list.
        return [float(v) for v in env]
    except Exception:
        # Defensive — never blank-out bars due to a math glitch.
        return [1.0] * int(n)


def waveform_bars(audio_bytes, n=96, normalize=True):
    """Read audio bytes → list[float] peak bars for display.

    Added `normalize` parameter (default True for
    backwards compat with output_waveform callers). When False, bars
    reflect the source's TRUE amplitude (peak ~0.3..0.95 typical for
    music files), so a gain-slider boost in the source-card template
    visibly pushes bars upward; clipping past 1.0 is visible (and gets
    flagged via the .clipping CSS class on the SVG container). When
    True, legacy peak-normalisation preserves the post-render output
    bars' "fill the box" presentation.
    """
    try:
        d, _ = sf.read(_io.BytesIO(audio_bytes))
        if d.ndim > 1:
            d = d.mean(axis=1)
        d = np.abs(d.astype(np.float32))
        if len(d) == 0:
            return []
        step = max(1, len(d) // n)
        bars = []
        for i in range(0, len(d), step):
            chunk = d[i:i + step]
            bars.append(float(np.max(chunk)) if len(chunk) else 0.0)
        bars = bars[:n]
        if normalize:
            pk = max(bars) if bars else 0.0
            if pk > 1e-9:
                bars = [v / pk for v in bars]
        return bars
    except Exception:
        return []


def io_curve_path_compressor(thr, ratio, knee=0.0):
    """SVG path string for compressor IO transfer curve (200×140 viewBox)."""
    pts = []
    for in_db in range(-60, 1, 2):
        if in_db < thr - knee / 2:
            out_db = in_db
        elif in_db > thr + knee / 2:
            out_db = thr + (in_db - thr) / ratio
        else:
            # soft knee
            diff = in_db - thr + knee / 2
            out_db = in_db + ((1 / ratio - 1) * diff * diff) / (2 * knee) if knee > 0 else in_db
        x = (1.0 + in_db / 60.0) * 200.0
        y = 140.0 * (1.0 - (1.0 + out_db / 60.0))
        y = max(0.0, min(140.0, y))
        pts.append(f'{x:.1f},{y:.1f}')
    if not pts:
        return 'M0,140 L200,0'
    return 'M' + ' L'.join(pts)


def curve_path_d(nodes):
    """SVG `d` attribute string for the morph curve. Implements the same
    Catmull-Rom-to-Bezier conversion as the JS in static/js/app_v2.js so
    the server-rendered first paint matches what JS would produce — no
    flash of straight L segments on initial mount.

    `nodes` is a list of {x, y, tension} in 0..1 coordinates with y
    interpreted as "up" (the engine convention). The path uses the same
    100×100 viewBox as _engine_curve.html with y inverted to SVG-down."""
    if not nodes or len(nodes) < 2:
        return ''
    # clamp + invert y just like the JS _rebuildCurvePath does
    pts = []
    for n in nodes:
        try:
            x = max(0.0, min(1.0, float(n.get('x', 0.0)))) * 100.0
            y = (1.0 - max(0.0, min(1.0, float(n.get('y', 0.0))))) * 100.0
            t = max(-1.0, min(1.0, float(n.get('tension', 0.0))))
        except (TypeError, ValueError):
            continue
        pts.append((x, y, t))
    if len(pts) < 2:
        return ''

    def P(i):
        return pts[max(0, min(len(pts) - 1, i))]

    d = f'M {pts[0][0]:.2f},{pts[0][1]:.2f}'
    for i in range(len(pts) - 1):
        p0 = P(i - 1); p1 = P(i); p2 = P(i + 1); p3 = P(i + 2)
        avgT = max(-1.0, min(1.0, (p1[2] + p2[2]) * 0.5))
        k    = max(0.0, min(0.25, (1.0 - avgT) / 6.0))
        c1x = p1[0] + (p2[0] - p0[0]) * k
        c1y = p1[1] + (p2[1] - p0[1]) * k
        c2x = p2[0] - (p3[0] - p1[0]) * k
        c2y = p2[1] - (p3[1] - p1[1]) * k
        d += (f' C {c1x:.2f},{c1y:.2f}'
              f' {c2x:.2f},{c2y:.2f}'
              f' {p2[0]:.2f},{p2[1]:.2f}')
    return d


# ── The render source ───────────────────────────────────────
# The toggle reads MORPH ▸ FX / SOURCE ▸ FX, but the state it reflects is the
# effects-source selector that already existed. These derive the two view
# values from that ONE key rather than adding a parallel pair that could drift
# out of step with what `_resolve_fx_input` actually feeds the chain.
#
# 'source' is a sentinel: SOURCE mode with nothing chosen yet. It is a real
# state, not a null — the toggle can be flipped before a source is picked, and
# the render must refuse with a reason rather than silently falling back to
# the morph output.
_RENDER_SOURCE_REFS = {'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', 'fx': 'previous'}


def render_source(s):
    """'morph' | 'source' — which signal feeds the chain."""
    sel = (s.get('fx', {}).get('source', {}) or {}).get('select', 'morph')
    return 'morph' if sel == 'morph' else 'source'


def render_source_ref(s):
    """'A'..'D' | 'previous' | None — which source, in SOURCE mode.

    None is the prompt state ("— choose a source —"), reached either by
    flipping the toggle to SOURCE before picking, or by loading a preset
    written that way.
    """
    sel = (s.get('fx', {}).get('source', {}) or {}).get('select', 'morph')
    return _RENDER_SOURCE_REFS.get(sel)


def adsr_overlay_path(env):
    """SVG polyline `d` attribute string for the dotted ADSR overlay.

    Bars carry the envelope but at near-default ADSR
    the shape is hard to read at a glance. This dotted reference line
    sits over the bars so the envelope is always visible. Mirrors the
    style of curve_path_d: takes a list of floats in 0..1, returns a
    `d` string in a 100×100 viewBox with y inverted SVG-down."""
    if not env:
        return ''
    n = len(env)
    parts = []
    for i, val in enumerate(env):
        x = (i / (n - 1)) * 100 if n > 1 else 50.0
        y = (1.0 - max(0.0, min(1.0, float(val)))) * 100.0
        parts.append(('M' if i == 0 else 'L') + f'{x:.2f},{y:.2f}')
    return ' '.join(parts)


def mseg_sample(segments, n=128):
    """Sample MSEG segments to a polyline of n points spanning x=0..1.

    The math here MUST mirror morph.py::SpectralMorpher._build_mseg
    exactly: piecewise interpolation with per-segment exponential
    tension. tension=0 -> linear; positive -> seg ** k where k < 1
    (bulges up); negative -> k > 1 (sags down). Out-of-range t values
    clamp to the first/last segment's y. Returns list[(x, y)] tuples
    in 0..1 coords with y "up" (engine convention).

    Used by both mseg_path_d (server-side SVG) and the JS canvas (via
    a mirror in app_v2.js) so visual preview matches audio render."""
    if not segments or len(segments) < 2:
        return [(0.0, 0.0), (1.0, 0.0)]

    pts = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        try:
            x = max(0.0, min(1.0, float(seg.get('x', 0.0))))
            y = max(0.0, min(1.0, float(seg.get('y', 0.0))))
            t = max(-1.0, min(1.0, float(seg.get('tension', 0.0))))
        except (TypeError, ValueError):
            continue
        pts.append((x, y, t))
    if len(pts) < 2:
        return [(0.0, 0.0), (1.0, 0.0)]

    pts.sort(key=lambda p: p[0])
    out = []
    for i in range(n):
        t = i / max(n - 1, 1)
        # Bracket-find: locate segment [p0, p1] containing t. For
        # n=128 and seg count <= 64 this O(n*k) is trivial.
        y = pts[0][1]
        if t <= pts[0][0]:
            y = pts[0][1]
        elif t >= pts[-1][0]:
            y = pts[-1][1]
        else:
            for j in range(len(pts) - 1):
                x0, y0, ten = pts[j]
                x1, y1, _   = pts[j + 1]
                if x0 <= t <= x1:
                    seg_len = max(x1 - x0, 1e-10)
                    local   = (t - x0) / seg_len
                    if abs(ten) > 1e-6:
                        # Same clamp range as morph.py::_build_mseg.
                        k = max(0.1, min(10.0, 2.0 ** (-ten * 2.0)))
                        local = local ** k
                    y = y0 + (y1 - y0) * local
                    break
        out.append((t, max(0.0, min(1.0, y))))
    return out


def mseg_path_d(segments, n=512):
    """Server-side SVG `d` attribute string for the MSEG mode envelope.
    Uses mseg_sample() so visual exactly matches the morpher's audio
    rendering. Same 100x100 viewBox as curve_path_d, y inverted to
    SVG-down convention.

    n is DRAW resolution only -- mseg_sample() (audio-facing, and the
    morph.py::_build_mseg mirror) is unchanged. 128 put a vertex every
    ~4px at canvas width, so high-tension bends read as visible facets."""
    samples = mseg_sample(segments, n)
    if not samples:
        return ''
    pts = [(x * 100.0, (1.0 - y) * 100.0) for (x, y) in samples]
    d = f'M {pts[0][0]:.2f},{pts[0][1]:.2f}'
    for x, y in pts[1:]:
        d += f' L {x:.2f},{y:.2f}'
    return d


def _stage_age(state):
    rt = state['stage1'].get('_render_time')
    if rt is None:
        return '???'
    diff = time.time() - rt
    if diff < 60:
        return f'{int(diff)} s'
    return f'{int(diff/60)} min'


# Cache the device-enumeration RESULT, not just a "we ran"
# flag. Previously `_DEVICES_CACHED = True` short-circuited the function
# entirely on subsequent calls, never writing the result into the
# passed-in `s`. This was a latent bug exposed by per-tab state:
# the first call (against legacy-singleton state) wrote True; every
# subsequent per-tab state created by the JS bootstrap got the
# `_make_default_state()` default of False AND short-circuited past
# the refresh, so it stayed False forever.
_DEVICES_CACHE = None  # tuple (audio_devices_list, sd_available_bool) or None


def _refresh_devices(s):
    """Populate `s['audio_devices']` and `s['sounddevice_available']`.

    Enumeration is cached at module level (audio devices rarely change
    mid-session and `sd.query_devices()` has noticeable latency on
    Windows). On cache miss, performs the enumeration. On cache hit,
    copies the cached result into the passed state."""
    global _DEVICES_CACHE
    if _DEVICES_CACHE is not None:
        # Cached path — must still WRITE into the passed `s` so per-tab
        # state dicts (created lazily by get_state) receive the result.
        s['audio_devices'] = list(_DEVICES_CACHE[0])
        s['sounddevice_available'] = _DEVICES_CACHE[1]
        return
    try:
        import sounddevice as sd
        devs = sd.query_devices()
        out_names = ['System Default']
        for d in devs:
            if d.get('max_output_channels', 0) > 0:
                name = d.get('name', '').strip()
                if name and name not in out_names:
                    out_names.append(name)
        s['audio_devices'] = out_names
        s['sounddevice_available'] = True
        _DEVICES_CACHE = (out_names, True)
    except ImportError as e:
        print(f"[ui_state._refresh_devices] sounddevice not installed: {e}")
        s['audio_devices'] = ['System Default']
        s['sounddevice_available'] = False
        _DEVICES_CACHE = (['System Default'], False)
    except Exception as e:
        # Used to silently swallow. Likely a PortAudio init error
        # or device enumeration glitch on Windows. Log the type+repr so
        # the user (and a future debug round) can see WHY it failed.
        import traceback
        print(f"[ui_state._refresh_devices] FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        s['audio_devices'] = ['System Default']
        s['sounddevice_available'] = False
        _DEVICES_CACHE = (['System Default'], False)


def _refresh_presets(s):
    """Sync s['presets'] from disk. Imported lazily to avoid circular imports
    at module load time."""
    try:
        from engine import presets as _presets
        raw = _presets.list_all()
        s['presets'] = [
            {'id':    p['filename'],
             'name':  p.get('name') or p['filename'],
             'saved': p.get('saved', '')}
            for p in raw
        ]
    except Exception:
        s['presets'] = s.get('presets', [])


# Coach (Direction B). One derived value drives the whole
# guided workflow: next_action names the single thing the user should do
# next, computed from readiness the server already tracks (no new inputs).
# steps carries the per-step 'done'|'now'|'idle' status for the panel-head
# pucks (step 7) and the coach rail (step 8).
_COACH_STEPS = ['sources', 'shape', 'algorithm', 'render', 'effects']
_ACTION_STEP = {
    'load_sources':    'sources',
    'render_stage1':   'render',
    'rerender_stage1': 'render',
    'add_effects':     'effects',
}


def _coach_model(s):
    active = sum(1 for src in s['sources'].values() if src['is_active'])
    if active < s['channels']:
        next_action = 'load_sources'
    elif not s['stage1']['ready']:
        next_action = 'render_stage1'
    elif s['fx']['stage1_stale']:
        next_action = 'rerender_stage1'
    else:
        next_action = 'add_effects'
    now = _COACH_STEPS.index(_ACTION_STEP[next_action])
    steps = [{'key': k,
              'status': 'done' if i < now else ('now' if i == now else 'idle')}
             for i, k in enumerate(_COACH_STEPS)]
    return {'next_action': next_action, 'steps': steps}


def wizard_gate(s):
    """(can_advance, reason) for the wizard's NEXT button.

    Owner QA 2026-08-09: "clicking next if you havent selected anything
    shouldnt be possible (i got to the effects stage of wizard and couldnt
    do anything because stage 4 was incomplete - confusing for a beginner)."

    NEXT was gated only on `step >= max`, so you could walk 1 → 5 with
    nothing loaded and arrive at a step whose only button is disabled. Each
    step already knew its own readiness — step 4's `_can`, step 5's `_can2`,
    step 1's `_both` — but the NAV never asked. This is that question, asked
    once, so the nav and the step bodies cannot disagree about whether a
    step is finished.

    ⚠ Advisory, not enforced. `wizard_step`'s contract is that junk is
    clamped and "the wizard must not be able to strand itself"; a
    server-side block would strand a user outright the first time one of
    these predicates is wrong about their state, which is a far worse
    failure than the one being fixed. The button is the affordance and the
    reason is the teaching; the route stays permissive.

    Gated ONLY where the next step genuinely consumes this step's output.
    Steps with a working default (engine, curve, batch settings) are not
    gated — a disabled button on a step that is already fine teaches the
    wrong lesson.
    """
    wiz = s.get('wizard') or {}
    step = wiz.get('step', 1)

    if wiz.get('mode') == 'batch':
        batch = wiz.get('batch') or {}
        if step == 1 and len((batch.get('files') or [])) < 2:
            return False, 'load at least two files first'
        if step == 2:
            live = [p for p in (batch.get('pairs') or [])
                    if not p.get('excluded')]
            if not live:
                return False, 'pair the files first — nothing is queued yet'
        return True, ''

    if step == 1:
        srcs = s.get('sources') or {}
        loaded = [k for k in ('A', 'B') if (srcs.get(k) or {}).get('filename')]
        if len(loaded) < 2:
            return False, 'load two sounds first'
    elif step == 4 and not (s.get('stage1') or {}).get('ready'):
        return False, 'render the morph first — the effects step works on it'
    return True, ''


# ── one source of truth for numeric field bounds ──────────────────────
# Owner QA 2026-08-09: "negative value possible on AGC attack time. check
# other fields for negatives. absolute values should be set where they
# apply, globally."
#
# The server was ALREADY right — set_param clamps agc_atk to [1, 2000].
# What was wrong is that the <input> shipped no `min`, so the browser
# accepted -50, the POST clamped it to 1, and `hx-swap="none"` meant the
# field never re-rendered. The box showed -50 while the engine used 1:
# not a validation hole, a DISPLAY that disagreed with the state it
# claimed to show, which is the worse of the two failures because nothing
# looks broken.
#
# Keyed by the input's `name`, which IS what set_param dispatches on, so
# the UI and the clamp cannot describe different ranges. `num()` reads
# this when a call site does not pass min_v/max_v explicitly, so adding a
# bound here reaches every field of that name without touching templates.
PARAM_BOUNDS = {
    'fx_tail_seconds':           (0.0, 10.0),
    'output_wet':                (0.0, 1.0),
    'preprocess_smooth':         (0, 1000),
    'conform_strength':          (0.0, 1.0),
    'conform_smooth':            (0.0, 1.0),
    'conform_pitch_sensitivity': (0.0, 10.0),
    'agc_atk':                   (1, 2000),
    'agc_rel':                   (1, 5000),
    'engine_amp':                (0.0, 4.0),
    'transient_strength':        (0.0, 1.0),
    'onset_align_amount':        (0.0, 1.0),
    'transient_protect':         (0.0, 200.0),
}


def build_context(active_tab='morph'):
    """Assemble Jinja template context from the active tab's state.
    Private _* keys excluded. Pulls per-tab state via
    get_state() (which reads flask.g.tab_id) instead of the legacy
    module-level singleton."""
    s = get_state()
    _refresh_presets(s)
    _refresh_devices(s)

    # Sources list. is_active is now the COMPUTED render-set flag
    # (loaded AND enabled AND, in 2-way, slotted); any of A..D may be the
    # active 2-way pair, so the old "C/D inactive in 2-way" override is gone.
    sources_out = []
    for i, k in enumerate(['A', 'B', 'C', 'D']):
        src = dict(s['sources'][k])
        # Per-source ADSR envelope sampled to match the source
        # waveform visualiser can shape its bars by the envelope (pro-
        # audio tools represent envelopes inside the waveform, not just
        # as a separate overlay curve). Cheap (144 floats, generate_adsr
        # is sub-millisecond). Computed for every source so the template
        # has it ready; the bars-loop multiplies amplitude by env[i].
        try:
            src_dur = src.get('duration', 0.0) or s['length']
            src['adsr_env'] = adsr_envelope_bars(
                src.get('adsr', {}), n=SOURCE_WAVEFORM_BARS, duration=src_dur)
            src['adsr_overlay_path'] = adsr_overlay_path(src['adsr_env'])
        except Exception:
            src['adsr_env'] = [1.0] * SOURCE_WAVEFORM_BARS
            src['adsr_overlay_path'] = ''
        # Explain import/render compatibility before the user renders.
        # Public metadata only; no decode or render-path mutation.
        src['compatibility'] = source_compatibility(src, s['length'])
        sources_out.append(src)

    # active_params readout from algorithms with mix > 0
    active_params = {}
    for alg in s['algorithms']:
        if alg['mix'] > 0.01:
            for p in alg.get('params', []):
                active_params[f"{alg['code']} {p['label']}"] = p['value']

    # Self-calibrating render-time estimate for the current
    # config, shown under the RENDER button (⚡/⚠/🐌 + rounded label). Best-
    # effort: a broken settings.json must never blank the morph view.
    try:
        render_est = render_estimate.estimate(s)
    except Exception:
        render_est = {'seconds': 0.0, 'tier': '⚡', 'label': '', 'cold': True,
                      'envelope_warning': ''}

    stage1_pub = {k: v for k, v in s['stage1'].items()
                  if not k.startswith('_')}
    stage1_pub['age'] = _stage_age(s)
    # Surface render warnings (stored under _warnings to keep them out of
    # the default _-prefix filter) so the template can paint them.
    stage1_pub['warnings'] = list(s['stage1'].get('_warnings') or [])
    # `outcome` is published SEPARATELY from
    # `warnings`, and the card's status line reads only `outcome`. That
    # separation is load-bearing: the pre-render envelope warning appended
    # below is the permanent resource notice the owner retired from this card
    # on 2026-08-03 ("a warning that is always on is not a warning", pinned by
    # tests/test_safe_envelope.py). Anything painting `stage1.warnings`
    # wholesale would put it straight back.
    stage1_pub['outcome'] = copy.deepcopy(s['stage1'].get('_outcome')) or None
    pre_render_warning = render_est.get('envelope_warning') or ''
    if pre_render_warning and pre_render_warning not in stage1_pub['warnings']:
        stage1_pub['warnings'].append(pre_render_warning)

    stage2_pub = {k: v for k, v in s['stage2'].items()
                  if not k.startswith('_')}
    stage2_pub['outcome'] = copy.deepcopy(s['stage2'].get('_outcome')) or None
    render_history_pub = [
        {k: copy.deepcopy(v) for k, v in item.items()
         if not str(k).startswith('_')}
        for item in (s.get('render_history') or [])
    ]

    # Engine view-model — copy the raw engine dict and inject the
    # pre-computed Catmull-Rom curve path so the template's first paint
    # matches what the JS would produce. Avoids a flash-of-straight-curve
    # before app_v2.js runs _rebuildCurvePath after mount.
    engine_view = dict(s['engine'])
    engine_view['curve_path'] = curve_path_d(s['engine'].get('curve_nodes') or [])
    # Server-side MSEG path so first paint matches the JS render
    # (avoids the flash-of-straight-line on initial mount).
    _mseg_state = s['engine'].get('mseg') or {}
    engine_view['mseg_path'] = mseg_path_d(_mseg_state.get('segments') or [])

    # Owner QA 2026-08-09 — computed once, read by _wizard_nav.html.
    _wiz_gate = wizard_gate(s)

    return {
        'active_tab': active_tab,
        'progress': 0,
        # Coach (Direction B): derived workflow model.
        # Pure function of flags the server already tracks; drives the
        # next-step beacon (step 6), panel-head pucks (7), coach rail (8).
        'coach': _coach_model(s),
        # Expose the active tab_id so base.html can emit the
        # <meta name="tm-tab" content="..."> tag the JS bootstrap
        # reads to attach X-TM-Tab on every subsequent request.
        'tab_id': _resolve_tab_id(),
        # App-wide settings (theme) for the <html data-theme>
        # attribute in base.html.
        'settings': dict(_APP_SETTINGS),
        'state': {
            'fft':          s['fft'],
            'overlap':      s['overlap'],
            'length':       s['length'],
            'channels':     s['channels'],
            'preset_name':  s['preset_name'],
            'active_preset':s['active_preset'],
            'presets':      s['presets'],
            'sample_rate':  s['sample_rate'],
            'device_out':   s['device_out'],
            'audio_devices':s['audio_devices'],
            'sounddevice_available': s['sounddevice_available'],
            'sources':      sources_out,
            'source_slots': list(s.get('source_slots') or [None, None]),
            'preprocess':   s['preprocess'],
            'algorithms':   s['algorithms'],
            # `algorithms` is a LIST (the canonical bank);
            # `algorithms_by_code` is the code→dict lookup the picker
            # resolves chips through. (`alg_slots` left with the blend
            # mixer, 2026-08-01.)
            'algorithms_by_code': {a['code']: a for a in s['algorithms']},
            # Owner call 2026-08-02 — the picker's "Lab" drawer is gone and
            # its two groups are now shown side by side, so the split has to
            # come from the SOURCE OF TRUTH rather than a template literal.
            # (Literals are exactly how the picker came to render five blank
            # chips: see ThePickerChipsTrackTheRegistry.) STFT_DOMAIN is the
            # real line — engines that morph frame-by-frame on a shared FFT
            # grid vs engines that build their own representation first.
            'stft_domain_codes': {a['code'] for a in s['algorithms']
                                  if a.get('engine_key') in STFT_DOMAIN},
            # Algorithm-picker reshape — single active engine CODE. Kept
            # because presets, undo and set_algorithm all write it, and it is
            # the record of what the USER picked.
            'morph_algorithm': s.get('morph_algorithm'),
            # What will ACTUALLY render. The
            # picker, its param cells and the wizard cards read this instead
            # of re-deriving a fallback chain in Jinja; that duplicated chain
            # is how the template came to disagree with the engine.
            'active_engine': resolve_active_engine(s)[0],
            # Does the ACTIVE engine actually read the
            # global FFT / OVERLAP controls? Measured, and declared once in
            # render_estimate beside the rest of the engine cost physics, so
            # the utility bar's cost badges and the Analyze recommendation
            # cannot claim a lever that does nothing for the current engine.
            'engine_reads_fft': (
                resolve_active_engine(s)[1] not in render_estimate.IGNORES_FFT),
            'engine_reads_overlap': (
                resolve_active_engine(s)[1]
                not in render_estimate.IGNORES_OVERLAP),
            # The sets themselves, by engine_key, for surfaces that ask about
            # an engine OTHER than the active one — the Analyze panel
            # recommends an engine alongside an FFT and an overlap, and two of
            # those three numbers do nothing when it recommends GRN.
            'engines_ignoring_fft': sorted(render_estimate.IGNORES_FFT),
            'engines_ignoring_overlap': sorted(render_estimate.IGNORES_OVERLAP),
            # The THIRD lever state, between "reads it" and
            # "ignores it": reads it, but analyses at a lower value of its
            # own. int, or None when the engine uses the global unchanged.
            # NMF is the only engine with a ladder today; the number is
            # computed in render_estimate from nmf.py's own gate and is
            # deliberately NOT restated in Jinja — a template copy of an
            # engine's constants is how five retired engines shipped as
            # blank picker chips.
            'engine_fft_effective': render_estimate.effective_fft(
                resolve_active_engine(s)[1], int(s.get('fft', DEFAULT_FFT))),
            # The render-source toggle's two values, DERIVED
            # from the effects-source selector rather than stored beside it.
            # One writer (`/fx/source/set`), one source of truth, so the
            # toggle and the resolver cannot disagree the way the picker and
            # the engine did before resolve_active_engine.
            'render_source': render_source(s),
            'render_source_ref': render_source_ref(s),
            # The audition crossfade between the cached dry and
            # wet buffers. Not a render parameter: nothing re-renders when it
            # moves, and it is applied at export/playback.
            'output_wet': float(s.get('output_wet', 1.0)),
            'output_view': s.get('output_view', 'auto'),
            'modmatrix':    s['modmatrix'],
            # The shared modulator registry, in the
            # owner-ruled ALPHABETICAL order (natural sort, so 'LFO 2'
            # precedes 'LFO 10'), plus each store's LIVE modulation-rate
            # ceiling. The morph store's grid is the analysis hop
            # (sr/(fft/overlap)/2 — ~5.4 Hz at 16384/4×); the FX store's is
            # the effects block (sr/512/2 ≈ 43 Hz). A rate above the ceiling
            # ALIASES — this is a physical limit the field must show, not a
            # nag.
            'modulators': sorted(
                s.get('modulators') or [],
                key=lambda m: (str(m.get('id', '')).rstrip('0123456789 '),
                               int(str(m.get('id', '0')).split()[-1])
                               if str(m.get('id', '0')).split()[-1].isdigit()
                               else 0)),
            'mod_ceiling_hz': {
                'morph': round(
                    SR_TARGET / max(1, s['fft'] // max(1, s['overlap'])) / 2.0,
                    2),
                'fx': round(SR_TARGET / 512.0 / 2.0, 2),
            },
            # Analyze Sources / Level Match — last recommendation (or None) so
            # the collapsible panel repaints after a full-page refresh. Undo is
            # global to the tab and lives in the utility bar.
            'source_analysis': s.get('source_analysis'),
            'undo_available': bool(s.get('undo_stack')),
            'undo_label': ((s.get('undo_stack') or [{}])[-1].get('label', '')
                           if s.get('undo_stack') else ''),
            # The REDO counterparts. Exposed here ahead of
            # the control that reads them, so the top-bar rework (which is out
            # with design) has the values waiting rather than needing a second
            # backend pass. Same shape as the undo pair by design: whatever
            # tooltip treatment the UNDO button ends up with applies verbatim.
            'redo_available': bool(s.get('redo_stack')),
            'redo_label': ((s.get('redo_stack') or [{}])[-1].get('label', '')
                           if s.get('redo_stack') else ''),
            'undo_hint': s.get('undo_hint', ''),
            'active_params':active_params,
            'stage1':       stage1_pub,
            'render_estimate': render_est,
            'render_history': render_history_pub,
            # The two comparison slots, as facts only.
            # `render_slots_public` never copies a buffer across, so this key
            # is safe in the same way `render_history` is.
            'render_slots': render_slots_public(s),
            # Wizard cursor (older in-memory states may
            # predate the key; default keeps them rendering)
            'wizard':       dict(s.get('wizard') or {'step': 1, 'mode': 'single'},
                                 can_advance=_wiz_gate[0],
                                 advance_hint=_wiz_gate[1]),
        },
        'engine':       engine_view,
        'stage1':       stage1_pub,
        'stage2':       stage2_pub,
        'render_history': render_history_pub,
        'render_slots': render_slots_public(s),
        'fx':           s['fx'],
        'device':       s['device'],
        # read by the num() macro so a field cannot offer a value its
        # own setter will refuse
        'param_bounds': PARAM_BOUNDS,
    }
