# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
NMF (Non-Negative Matrix Factorisation) Morph Algorithm  v0.8

Decomposes each source spectrogram  S ≈ W × H  where:
  W  (nbins × K)  — spectral basis atoms (timbral templates)
  H  (K × frames) — activations (how each atom evolves over time)

Morphing interpolates W and H (independently when the user supplies
nmf_timbre_alpha / nmf_rhythm_alpha overrides), reconstructs the
magnitude spectrum, recombines with circularly-interpolated phase, then
istfts. The result is energy-matched to morph-weighted input RMS so
NMF sits at the same loudness as the other algorithms.

v0.8 changes (NMF stabilisation):
  - Direct sklearn.decomposition.NMF call (bypassing the librosa wrapper)
    for seedable decompositions. Every call with the same (audio_bytes,
    n_fft, hop, K, max_iter, tol, seed) tuple IN THE SAME ENVIRONMENT
    produces bit-identical W and H. See the reproducibility contract on
    `_decompose_cached` for what "same environment" covers — this bullet
    used to claim bit-identity "across BLAS threads", which is false and
    was measured to be false; the honest cross-thread guarantee is a
    tolerance, not an equality.
  - Module-level LRU cache (maxsize=16) on the decomposition helper.
    Renders that change only morph params but reuse the same source audio
    + NMF settings skip the ~50ms decomposition.
  - init='nndsvda' (NNDSVD with average for zeros) replaces 'random' —
    same determinism guarantee given random_state, much better starting
    basis for the CD solver, faster convergence on real audio.
  - sklearn ConvergenceWarning captured via warnings.catch_warnings and
    surfaced into self.cfg.warnings (was going to stderr only). User now
    sees "NMF: didn't converge in 500 iterations" in the UI warnings.
  - K is clamped against the smaller of the two source spectrograms so
    Wa and Wb always have matching second-dim and morph multiplication
    doesn't trip on shape mismatch.
  - Fixed pre-existing latent bug: the inner-handler's STFT fallback
    referenced warp_fn from out-of-scope; now passes None explicitly.

K (nmf_k) controls decomposition richness:
  8  = fast/coarse
  16 = balanced (default — matches the shipped UI value)
  24 = richer
  48 = detailed
  64+= slow

If sklearn is missing, the algorithm falls back to STFT with a warning.
"""
import numpy as np
import traceback
import warnings as _warnings
from functools import lru_cache

from .base import (MorphAlgorithm, trim_pad, circ_lerp, energy_match,
                   RenderAborted, check_cancel, build_onset_warp)
from engine.config import SR_TARGET

try:
    from sklearn.decomposition import NMF as _SKNMF
    from sklearn.exceptions import ConvergenceWarning as _ConvergenceWarning
    _SKNMF_OK = True
except ImportError:
    _SKNMF = None
    _ConvergenceWarning = None
    _SKNMF_OK = False


# ── Module-level cache ────────────────────────────────────────────────────────
#
# Decompositions are pure functions of (audio bytes, n_fft, hop, K, max_iter,
# tol, seed). Cache at module level so multiple Flask requests in the same
# worker process can hit the cache when only morph parameters changed.
#
# tol joined the key — it is now a
# user lever (was a hardcoded 1e-4), and a different tolerance produces a
# different decomposition, so it MUST distinguish cache entries.
#
# maxsize=16 holds ~4 distinct sources × 4 distinct K-or-other-setting combos,
# at ~2-5 MB each. RAM budget: ~30-80 MB. Eviction is LRU.

@lru_cache(maxsize=16)
def _decompose_cached(audio_key: bytes, n_fft: int, hop: int,
                      K: int, max_iter: int, tol: float, seed: int) -> tuple:
    """
    Decompose a magnitude spectrogram into W (basis) × H (activations).

    The audio bytes argument IS the cache key — caller passes
    `audio.astype(np.float64).tobytes()`. Identical float64 samples →
    identical bytes → cache hit.

    REPRODUCIBILITY CONTRACT — two different promises, stated separately
    because conflating them is how this docstring was wrong before.

      SAME ENVIRONMENT, EXACT. Same (audio_bytes, n_fft, hop, K, max_iter,
      tol, seed) on the same machine, same library build and the same BLAS
      thread count returns W and H that are array-equal, bit for bit.
      sklearn's random_state pins the nndsvda init and the CD solver is
      deterministic, so nothing else can move. This is what presets and the
      render cache rely on, and it is worth keeping.

      ACROSS THREAD COUNTS / ENVIRONMENTS, A TOLERANCE — NOT EQUALITY.
      BLAS reduction order changes with the thread count, so the factors
      differ in the low bits and the difference then compounds over the
      iterations. The difference was measured on this installation
      using ten seconds of seeded
      noise at n_fft 2048 / hop 512 / K 16 / 500 iterations / tol 1e-4 /
      seed 42, cache cleared before every solve, with
      `threadpoolctl.threadpool_limits` at 1, 4 and 1 threads:

          1 vs 1 threads : W and H array-equal
          1 vs 4 threads : NOT array-equal — max |dW| 9.65e-14,
                           max |dH| 2.12e-11, and the reconstruction W@H
                           differs by -261.77 dB relative

      -262 dB is roughly 44 bits below the signal and some 170 dB below
      anything a float32 render could carry, let alone a listener. So the
      correct statement is "cross-thread agreement to a stated tolerance",
      and the tolerance that has been measured is a relative reconstruction
      difference far below -200 dB. Pinned by
      `tests/test_nmf_thread_repeatability_2026_09_07.py`, which asserts the
      same-thread equality and the cross-thread TOLERANCE, and deliberately
      does not assert cross-thread equality.

      Do not spend audio quality defending these LSBs. If a real improvement
      to the decomposition changes them, that is not a regression.

    Returns (W, H, warning_message_or_None).
    """
    import librosa  # deferred so importing this module doesn't pull librosa

    audio = np.frombuffer(audio_key, dtype=np.float64)
    S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop))

    warning_msg = None
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always", _ConvergenceWarning)
        model = _SKNMF(
            n_components=K,
            init='nndsvda',
            solver='cd',
            random_state=seed,
            max_iter=max_iter,
            tol=tol,
        )
        # sklearn.NMF expects X of shape
        # (n_samples, n_features). librosa.stft returns (bins, frames).
        # v0.7 used librosa.decompose.decompose(S, ...) which transposed
        # internally; v0.8 switched to direct sklearn.NMF and lost that
        # transpose. Without it sklearn treats freq bins as "samples" and
        # frames as "features" — the math is dimensionally valid but
        # semantically scrambled, and any silent-tail audio causes the CD
        # solver with nndsvda init to collapse to all-zero.
        # This explains the silent output.
        H_transposed = model.fit_transform(S.T)   # (frames, K)
        W = model.components_.T                    # (bins, K)
        H = H_transposed.T                         # (K, frames)

        # Match v0.7's librosa.decompose.decompose(sort=True) semantics:
        # sort components by total activation energy descending so Wa[:,k]
        # and Wb[:,k] morph the same energy-rank atom across sources
        # rather than arbitrary sklearn ordering (kick ↔ hat etc).
        order = np.argsort(-H.sum(axis=1))
        W = W[:, order]
        H = H[order, :]

        # NMF level fix — each
        # atom's scale is split ARBITRARILY between its W column and H row
        # (any c: (cW_k, H_k/c) reconstructs identically), and sklearn never
        # pins it. Per-source reconstructions W@H are immune, but the morph's
        # mid-interpolation cross-terms (Wa·Hb, Wb·Ha) inherit two unrelated
        # scale choices and can manufacture magnitude bursts the RMS-only
        # energy_match cannot see. Normalise every basis column to unit L2 and
        # carry its norm into the activation row: reconstruction-preserving
        # (endpoint renders bit-identical, verified), pairing-neutral (the
        # energy-rank sort above already ran; the Hungarian cost is cosine,
        # scale-invariant by design), and the interpolation becomes well-posed
        # with all scale living in H. A zero-norm (silent) atom divides by 1.
        # ("bit-identical" above is the same-environment promise from this
        # function's reproducibility contract — the endpoint renders were
        # compared before and after this change on one machine at one thread
        # count. It is not a cross-thread claim; see that contract.)
        norms = np.linalg.norm(W, axis=0, keepdims=True)
        safe = np.where(norms > 0, norms, 1.0)
        W = W / safe
        H = H * safe.T

        for w in caught:
            if issubclass(w.category, _ConvergenceWarning):
                warning_msg = (
                    f"NMF: solver did not converge in {max_iter} iterations "
                    f"(K={K}, frames={S.shape[1]}). Output may be slightly "
                    f"smeared; try reducing K or raising nmf_max_iter."
                )
                break

    return W, H, warning_msg


# ── Atom pairing ────────────────────────
#
# NMF decomposes each source into K atoms (W columns + H rows). The morph
# multiplies A's atom k with B's atom k — so WHICH of A's atoms morphs into
# WHICH of B's decides what turns into what. Historically ("Legacy") the pairing
# is by shared energy rank: _decompose_cached sorts each source's atoms by total
# activation energy descending, so rank-0↔rank-0 etc. That is arbitrary across
# dissimilar sources (a kick can pair with a hi-hat purely because both rank 0).
#
# Spectral / Spectral+Rhythm re-pair B's atoms to A's by MINIMUM-COST assignment
# (Hungarian), so timbrally — and optionally rhythmically — similar atoms morph
# into one another. Deterministic (scipy's solver is deterministic; ties resolve
# by a fixed rule) and therefore preset-reproducible. Legacy is untouched: the
# reorder is skipped entirely, preserving the original Legacy render byte for byte.

# Determinism model:
#   BLAS threads are pinned in engine/config.py (OPENBLAS=4, OMP/MKL=1), so the
#   cost matmuls are reproducible on a machine — the same model the existing
#   energy-rank sort in _decompose_cached already relies on. "On a machine" is
#   load-bearing and is the whole promise: if the thread count is overridden
#   (threadpool_limits, a different install, another platform) the FACTORS
#   themselves already differ before any cost is computed — measured 9.65e-14
#   in W and 2.12e-11 in H at K 16 — so nothing downstream of them can be
#   bit-identical across thread counts either. The "~1e-14" figure below is
#   about noise in the cosine COST matrix, not about W and H. On TOP of that we
#   add a canonical, non-separable tie-break (below) so that when two atoms are
#   near-identical (cost gap under _TIE_EPS·K²) the assignment resolves the same
#   way regardless of BLAS reduction order. A separable f(i)+g(j) bias is a
#   no-op over a permutation (constant sum), so the tie-break MUST couple i and
#   j — hence the i·j term. _TIE_EPS sits far above float64 matmul noise
#   (~1e-14) and far below any audible cosine-distance gap (≥~1e-3 for distinct
#   atoms), so it never reorders a meaningful pairing.
_TIE_EPS = 1e-12


def _atom_assignment(Wa, Ha, Wb, Hb, mode):
    """Column permutation `perm` for B's atoms so B atom perm[i] pairs with
    A atom i under the chosen cost. `mode` is 'spectral' (cosine distance
    between the W spectral atoms) or 'spectral_rhythm' (spectral ⊕ the
    activation-envelope cosine distance). Wa/Wb are (bins, K); Ha/Hb are
    (K, frames) on a COMMON time grid (caller resamples Hb→Hb_r first).
    Cosine distance is scale-invariant, so an atom's overall gain doesn't
    bias the match — only its shape does. The 'legacy' identity case is
    handled upstream (no reorder), so this is only called for reordering.
    """
    from scipy.optimize import linear_sum_assignment

    def _unit(M, axis):
        # Exact scale-invariance: divide by the true norm (no additive floor,
        # which would collapse the cosine of a legitimately quiet atom toward
        # 0). A genuinely zero-norm atom maps to the zero vector → cosine 0.
        n = np.linalg.norm(M, axis=axis, keepdims=True)
        return np.divide(M, n, out=np.zeros_like(M, dtype=float), where=n > 0)

    # Spectral cost ∈ [0, 1] (cosine ≥ 0 for non-negative atoms); the rhythm
    # term adds a second [0, 1], so spectral_rhythm cost ∈ [0, 2].
    cost = 1.0 - (_unit(Wa, 0).T @ _unit(Wb, 0))              # spectral shape
    if mode == 'spectral_rhythm':
        cost = cost + (1.0 - (_unit(Ha, 1) @ _unit(Hb, 1).T))  # + timing
    if not np.isfinite(cost).all():
        # Finite W/H can't produce this (decomposition would have failed
        # earlier); guard so a hypothetical non-finite cost routes to the
        # caller's declared Legacy fallback instead of a raw solver raise.
        raise ValueError("non-finite NMF pairing cost")
    K = cost.shape[1]
    idx = np.arange(K, dtype=float)
    cost = cost + _TIE_EPS * np.outer(idx, idx)              # canonical ties
    _row, col = linear_sum_assignment(cost)
    return col


# Canonical spelling → mode. Exact match (not substring) so a hand-edited or
# forward-compat preset value like 'no_rhythm' or 'spectralize' can't silently
# select a reordering mode — unknown falls through to the byte-identical Legacy.
_PAIRING_ALIASES = {
    'legacy': 'legacy',
    'spectral': 'spectral',
    'spectral+rhythm': 'spectral_rhythm',
    'spectral_rhythm': 'spectral_rhythm',
}


def _resolve_pairing_mode(raw):
    """Map the UI select value ('Legacy' / 'Spectral' / 'Spectral+Rhythm') to
    a canonical mode. Anything unrecognised → legacy (the safe default)."""
    return _PAIRING_ALIASES.get(str(raw).strip().lower(), 'legacy')


# ── Class ─────────────────────────────────────────────────────────────────────

class NMFMorph(MorphAlgorithm):
    """Audio-domain algorithm — get_frame_fn() returns None (inherited default)."""

    def morph(self, a, b, env, warp_fn=None) -> np.ndarray:
        if not _SKNMF_OK:
            self.cfg.warnings.append(
                "NMF: scikit-learn missing; rendered with STFT fallback.")
            from .stft import STFTMorph
            return STFTMorph(self.cfg).morph(a, b, env, warp_fn)
        try:
            # warp_fn was accepted and silently
            # discarded — Onset Align looked applied and did nothing. Since
            # `bb98c26` the engine aligns B's activations to A via its OWN
            # onset DTW (the ALIGN control), so the old "onset alignment is
            # not supported" text became misleading: the
            # engine aligns by default; what it ignores is the APP-LEVEL
            # pair warp specifically. Say that.
            if warp_fn is not None:
                self.cfg.warnings.append(
                    "NMF: Onset Align's pair warp is not applied by this "
                    "engine — NMF aligns B's activations to A with its own "
                    "onset matching (the ALIGN control; set it to Linear "
                    "to disable that too).")
            return self._nmf_morph(a, b, env)
        except RenderAborted:
            raise
        except Exception as e:
            traceback.print_exc()
            self.cfg.warnings.append(
                f"NMF: general failure ({str(e)}); rendered with STFT fallback.")
            from .stft import STFTMorph
            return STFTMorph(self.cfg).morph(a, b, env, warp_fn)

    def _nmf_morph(self, a, b, env) -> np.ndarray:
        import librosa
        N        = self.N
        K_req    = int(self.alg_params.get('nmf_k', 16))
        nf       = len(env)
        out_n    = self.out_n
        max_iter = int(self.alg_params.get('nmf_max_iter', 500))
        seed     = int(self.alg_params.get('nmf_seed', 42))
        # Convergence tolerance (was hardcoded 1e-4).
        # Clamp to a sane range; tighter (lower) = cleaner, less-smeared
        # decomposition at more iteration cost.
        tol      = float(self.alg_params.get('nmf_tol', 1e-4))
        tol      = max(1e-7, min(1e-3, tol))

        # NMF internal STFT size, quality-gated
        # on the GLOBAL FFT (the quality preset sets it: BALANCED 16384, HQ
        # 32768, MAX 65536). BALANCED min(N,2048), HQ
        # min(N,4096), MAX min(N,8192). Was frozen at min(N,2048) — atoms are
        # well captured there, but the owner principle is to expose the detail/
        # time trade rather than cap it silently. Keys off N so CUSTOM FFTs
        # gate correctly too. Larger n_fft ⇒ larger W/H + a fresh decomposition
        # (the cache key already includes n_fft).
        if N >= 65536:      # MAX preset (or CUSTOM ≥ 65536)
            nmf_fft_cap = 8192
        elif N >= 32768:    # HQ
            nmf_fft_cap = 4096
        else:               # FAST / BALANCED
            nmf_fft_cap = 2048
        N_nmf   = min(N, nmf_fft_cap)
        hop_nmf = N_nmf // 4
        bins    = N_nmf // 2 + 1

        # At 8192 the hop is N//4 = 2048 (~46 ms),
        # so fine timbral detail comes at the cost of temporally smearing the
        # activations (rhythm). 4096 (~23 ms hop) is the safe step. Warn rather
        # than cap — the lever is deliberate.
        if N_nmf >= 8192:
            self.cfg.warnings.append(
                "NMF: internal FFT at 8192 captures the finest timbral detail "
                "but its ~46 ms hop can smear rhythmic activations. 4096 (HQ) "
                "is the safe step if the rhythm feels mushy.")

        # K must be ≤ min(n_samples, n_features) for sklearn. Compute
        # frame counts for both sources and clamp K against the smaller
        # one. Same K for A and B → Wa.shape[1] == Wb.shape[1] → morph
        # multiplication can't trip on shape mismatch later.
        def _est_frames(audio):
            return max(1, (len(audio) - N_nmf) // hop_nmf + 1)

        frames_a = _est_frames(a)
        frames_b = _est_frames(b)
        K = max(1, min(K_req, bins - 1, frames_a - 1, frames_b - 1))
        if K < K_req:
            self.cfg.warnings.append(
                f"NMF: K reduced from {K_req} to {K} due to short audio "
                f"(min frames available: {min(frames_a, frames_b)}). Load "
                "longer sources for richer decomposition."
            )

        # Float64 throughout: cache key is exact float64 bytes; sklearn
        # operates in float64 internally given float64 input; BLAS noise
        # at ~1e-15 is well below the NMF tolerance.
        a64 = a.astype(np.float64)
        b64 = b.astype(np.float64)

        try:
            check_cancel(self.cfg.cancel)
            Wa, Ha, warn_a = _decompose_cached(
                a64.tobytes(), N_nmf, hop_nmf, K, max_iter, tol, seed)
            check_cancel(self.cfg.cancel)
            Wb, Hb, warn_b = _decompose_cached(
                b64.tobytes(), N_nmf, hop_nmf, K, max_iter, tol, seed)
            check_cancel(self.cfg.cancel)
        except RenderAborted:
            raise
        except Exception as e:
            self.cfg.warnings.append(
                f"NMF: decomposition failed ({str(e)}); rendered with STFT fallback.")
            from .stft import STFTMorph
            return STFTMorph(self.cfg).morph(a, b, env, None)

        # Surface per-source convergence warnings into the UI warnings list.
        # Re-emitted on every render so a cached decomposition still flags
        # the issue to a user who didn't see the first render's warning.
        if warn_a:
            self.cfg.warnings.append(f"Source A — {warn_a}")
        if warn_b:
            self.cfg.warnings.append(f"Source B — {warn_b}")

        # Work in NMF frame space.
        nf_nmf = Ha.shape[1]

        # ── DTW-aligned activations ────────
        # The old mapping was a LINEAR time-stretch of B's activations onto
        # A's frame timeline, so mid-morph rhythm was a superposition of two
        # unrelated grids — every event rendered twice unless the sources
        # happened to line up. Now the same onset machinery the OLA engines
        # trust (detect_onsets rebuilt + anchor acceptance, `801bd0f`)
        # builds a monotonic warp of B's timeline onto A's, and B's
        # activations are SAMPLED THROUGH IT — B's events land on A's event
        # grid, so the H blend crossfades corresponding events instead of
        # stacking neighbouring ones. build_onset_warp returns None on
        # insufficient/degenerate anchors and the mapping falls back to the
        # exact legacy linear stretch — an honest fallback, declared by the
        # anchors themselves rather than assumed.
        #
        # Times are mapped in RENDER fractions (the warp's own convention):
        # Output frame i sits at sample
        # i*hop_nmf, i.e. render fraction i*hop_nmf/out_n; the warped
        # fraction converts back to a B frame index the same way. nmf_align
        # = 'linear' restores the pre-DTW mapping byte-for-byte.
        align = str(self.alg_params.get('nmf_align', 'dtw')).strip().lower()
        warp = None
        if align != 'linear':
            warp = build_onset_warp(a64, b64, SR_TARGET, hop_nmf, out_n)
        nb_h = Hb.shape[1]
        pos_b_map = None      # B's warped frame position, shared with PHASE
        if warp is not None and nb_h > 1:
            t_a = np.minimum(np.arange(nf_nmf, dtype=float) * hop_nmf
                             / float(max(out_n, 1)), 1.0)
            # warp is a scalar closure (np.interp wrapped in float()) —
            # evaluate per frame; nf_nmf is a few hundred.
            t_b = np.clip(np.array([float(warp(float(t))) for t in t_a]),
                          0.0, 1.0)
            pos_b = t_b * float(max(out_n, 1)) / float(hop_nmf)
            pos_b = np.clip(pos_b, 0.0, nb_h - 1.0)
            pos_b_map = pos_b
            grid = np.arange(nb_h, dtype=float)
            Hb_r = np.empty((Hb.shape[0], nf_nmf))
            for k in range(Hb.shape[0]):
                Hb_r[k, :] = np.interp(pos_b, grid, Hb[k, :])
        elif nb_h != nf_nmf:
            # Legacy linear time-stretch, byte-identical to the pre-DTW code.
            Hb_r = np.zeros((Hb.shape[0], nf_nmf))
            t_in  = np.linspace(0, 1, nb_h)
            t_out = np.linspace(0, 1, nf_nmf)
            for k in range(Hb.shape[0]):
                Hb_r[k, :] = np.interp(t_out, t_in, Hb[k, :])
        else:
            Hb_r = Hb.copy()

        # Re-pair B's atoms to A's under the selected
        # mode. Runs AFTER the Hb→Hb_r resample so Ha and Hb_r share A's frame
        # grid (the rhythm cost compares activation envelopes frame-for-frame).
        # Legacy skips entirely (byte-identical). K==1 has nothing to permute.
        # A solver import/shape failure degrades to Legacy with a warning rather
        # than failing the render.
        pair_mode = _resolve_pairing_mode(self.alg_params.get('nmf_pairing', 'Legacy'))
        if pair_mode != 'legacy' and K > 1:
            try:
                perm = _atom_assignment(Wa, Ha, Wb, Hb_r, pair_mode)
                # Build both reordered arrays before rebinding EITHER — an
                # allocation/index failure on the second must not leave B's
                # atoms half-permuted (Wb moved, Hb_r not). Atomic swap → the
                # except degrades cleanly to Legacy (unreordered) pairing.
                new_wb, new_hb = Wb[:, perm], Hb_r[perm, :]
                Wb, Hb_r = new_wb, new_hb
            except (ImportError, ValueError, np.linalg.LinAlgError,
                    MemoryError) as e:
                self.cfg.warnings.append(
                    f"NMF: {pair_mode.replace('_', '+')} atom pairing unavailable "
                    f"({e}); paired by energy rank (Legacy).")

        env_nmf = np.interp(np.linspace(0, 1, nf_nmf),
                            np.linspace(0, 1, nf), env)

        # Decoupled timbre (W) and rhythm (H) morph. If a >=0 override is
        # supplied for either via alg_params, that fixed alpha is used
        # instead of the morph envelope for that dimension.
        #
        # Robust override parse.
        # The UI exposes these as a select whose default is the string 'FOLLOW'
        # (track the morph envelope); numeric strings ('0.50') decouple. Anything
        # non-numeric (incl. 'FOLLOW') resolves to the −1 follow sentinel. This
        # also restores the engine's own intent: a MISSING key follows the
        # envelope. (The previous UI numeric default of 0.5 silently froze the
        # timbre at a fixed 50/50 — owner's ears-confirmed morph-independence.)
        def _alpha_override(key):
            v = self.alg_params.get(key, -1.0)
            try:
                return float(v)
            except (TypeError, ValueError):
                return -1.0   # 'FOLLOW' / non-numeric → follow the morph envelope
        t_off = _alpha_override('nmf_timbre_alpha')
        r_off = _alpha_override('nmf_rhythm_alpha')

        # Continuous timbre/rhythm depth as mod
        # destinations. mm.get(target, base, i, nf) returns `base` unchanged
        # when no route targets it, so the per-frame base (the static override
        # OR the morph envelope) is preserved byte-for-byte when unrouted; a
        # route makes the W/H blend depth travel over time without re-running
        # the NMF decomposition (Wa/Wb/Ha/Hb_r are fixed bases).
        mm = getattr(self.cfg, 'mm', None)
        mod_t = mm is not None and mm.has_target('nmf_timbre_alpha')
        mod_r = mm is not None and mm.has_target('nmf_rhythm_alpha')

        interp_S = np.zeros((bins, nf_nmf))
        for i in range(nf_nmf):
            alpha    = float(env_nmf[i])
            a_timbre = t_off if t_off >= 0 else alpha
            a_rhythm = r_off if r_off >= 0 else alpha
            if mod_t:
                a_timbre = mm.get('nmf_timbre_alpha', a_timbre, i, nf_nmf)
            if mod_r:
                a_rhythm = mm.get('nmf_rhythm_alpha', a_rhythm, i, nf_nmf)

            W_i = (1 - a_timbre) * Wa + a_timbre * Wb
            H_i = (1 - a_rhythm) * Ha[:, i] + a_rhythm * Hb_r[:, i]
            interp_S[:, i] = np.maximum(W_i @ H_i, 0)

        # Phase from the float64 source STFTs (NOT cached — phase is cheap
        # and gets new for every render to avoid stale-phase artefacts).
        Sa_c = librosa.stft(a64, n_fft=N_nmf, hop_length=hop_nmf)
        Sb_c = librosa.stft(b64, n_fft=N_nmf, hop_length=hop_nmf)
        ph_a = np.angle(Sa_c); mg_a = np.abs(Sa_c)
        ph_b = np.angle(Sb_c); mg_b = np.abs(Sb_c)
        # Independent per-source
        # phase indices: each source is sampled across its OWN frame
        # count, and an empty source leaves interp_ph at zeros (no crash).
        #
        # ── Accumulated-IF phase ──────────
        # The old rule was `circ_lerp(ph_a, ph_b, alpha)` per frame — a
        # circular average of two UNRELATED absolute phases, attached to a
        # magnitude neither source had. Frame to frame that average moves
        # incoherently (the two phase fields advance at different rates per
        # bin), so the istft's overlap-add fought itself — the same defect
        # class the TRN-IF lane closed for TRANSPORT.
        #
        # Now the phase ACCUMULATES: each output frame advances the
        # previous frame's phase by a MAGNITUDE-WEIGHTED blend (stft.py's
        # `_blend_if` — the 2026-07-30 rule) of the two sources' LOCAL
        # instantaneous-frequency advances (their frame-to-frame phase
        # deltas, unwrapped around the bin's expected hop advance). Both
        # spectrograms share hop_nmf, so blending per-hop advances is
        # dimensionally exact. Magnitude weighting is load-bearing, not a
        # refinement: an alpha-only blend drags a strong partial's advance
        # toward the OTHER source's noise advance at that bin — measured
        # on the 440/660 sustained pair, alpha-only accumulation TRIPLED
        # the envelope ripple the accumulation was supposed to remove
        # (0.086 -> 0.272); the magnitude-weighted rule is the fix, the
        # same lesson _blend_if's own docstring records for STFT. The
        # seed frame is the old circular blend — one frame, no
        # accumulation to disturb.
        #
        # At alpha 0 the blended advance IS A's advance and the sum
        # telescopes: phi_i = ph_a[:, 0] + SUM dph_a = ph_a[:, i] modulo
        # 2*pi — the endpoint phase is EXACT in the complex domain, which
        # the old absolute-blend rule already had (circ_lerp at 0 is
        # ph_a), so endpoints are preserved while mid-morph frames become
        # progressive rather than re-averaged.
        na = ph_a.shape[1]
        nb = ph_b.shape[1]
        interp_ph = np.zeros((bins, nf_nmf))
        if na > 0 and nb > 0:
            omega = (2.0 * np.pi * np.arange(bins) * hop_nmf
                     / float(N_nmf))[:, None]
            def _if_adv(ph):
                # Per-hop phase advance, unwrapped around the expected
                # bin advance: principal value of (delta - omega) + omega.
                d = np.diff(ph, axis=1) - omega
                return (d + np.pi) % (2.0 * np.pi) - np.pi + omega
            adv_a = _if_adv(ph_a) if na > 1 else np.zeros((bins, 0))
            adv_b = _if_adv(ph_b) if nb > 1 else np.zeros((bins, 0))
            # B's read position — the magnitude lane read
            # B through the DTW warp (Hb_r above) while this loop still read
            # B's phase advance and magnitude weight at the UN-warped linear
            # index. On the lane's own burst fixture the two disagreed on
            # 379/388 frames, mean ~150 ms — B's phase was driven from
            # roughly the shift the alignment had just removed, precisely at
            # the transients the lane exists to align. The phase now follows
            # the SAME map as the magnitude (nearest frame; wrapped-advance
            # blending has no meaningful sub-frame interpolation). Without a
            # warp this reduces to the previous linear index exactly.
            if pos_b_map is not None and nb > 1:
                ib_at = np.minimum(np.rint(pos_b_map).astype(int), nb - 1)
            else:
                ib_at = np.minimum((np.arange(nf_nmf) * nb)
                                   // max(nf_nmf, 1), nb - 1)
            interp_ph[:, 0] = circ_lerp(ph_a[:, 0], ph_b[:, int(ib_at[0])],
                                        float(env_nmf[0]))
            from .stft import _blend_if
            zeros = np.zeros(bins)
            for i in range(1, nf_nmf):
                alpha = float(env_nmf[i])
                ia = min(int(i * na // max(nf_nmf, 1)), na - 1)
                ib = int(ib_at[i])
                da = (adv_a[:, min(max(ia - 1, 0), adv_a.shape[1] - 1)]
                      if adv_a.shape[1] else zeros)
                db = (adv_b[:, min(max(ib - 1, 0), adv_b.shape[1] - 1)]
                      if adv_b.shape[1] else zeros)
                adv = _blend_if(mg_a[:, ia], da, mg_b[:, ib], db, alpha)
                interp_ph[:, i] = interp_ph[:, i - 1] + adv

        full = interp_S * np.exp(1j * interp_ph)
        out  = librosa.istft(full, hop_length=hop_nmf,
                             n_fft=N_nmf, length=out_n)

        # Avoid clicks at the inverse STFT boundary.
        #
        # When source A is shorter than out_n (user-trimmed halves test,
        # any preset where trim < length), interp_S
        # carries nf_nmf frames covering ~len(a) samples. librosa.istft
        # with length=out_n reconstructs from those frames then zero-
        # pads to out_n. The last frame's Hann-windowed contribution
        # peaks at sample (nf_nmf-1)*hop+N/2 — if reconstruction energy
        # is non-zero there but suddenly zero-padded after, the
        # discontinuity manifests as a half-window transient. Observed
        # on trimmed halves at peak 48.3 pre-normalise; downstream
        # energy_match then scales the real content down to compensate,
        # making the click subjectively dominant.
        #
        # Fix: locate the natural content-end sample, search backward
        # ±5ms for the nearest signal zero-crossing, cosine-fade over
        # ~3ms ending exactly on the zero-crossing, hard-zero past it.
        # No-op when content fills out_n (content_end >= len(out)) or
        # when no zero-crossing falls in the search window.
        #
        # content_end formula: librosa.istft with center=True (default)
        # trims N/2 from each end of the overlap-add buffer, so the
        # final usable sample is (nf_nmf - 1) * hop. Using that exact
        # boundary (NOT + N/2) places the fade INSIDE real content and
        # hard-zeros the istft tail region where the boundary transient
        # lives. Empirically: with + N/2 the fade only attenuates the
        # click by ~60% (peak 0.49 observed); without it the click
        # falls past zc_sample and is hard-zeroed entirely.
        content_end = (nf_nmf - 1) * hop_nmf
        if content_end < len(out) - 1:
            search_radius = int(0.005 * SR_TARGET)        # ±5 ms
            search_lo = max(1, content_end - search_radius)
            search_hi = min(len(out), content_end + 1)
            if search_hi > search_lo + 1:
                seg = out[search_lo:search_hi]
                # Zero-crossings = sign-change indices within seg.
                zcs = np.where(np.diff(np.signbit(seg)))[0]
                if len(zcs):
                    target = (content_end - search_lo)
                    zc_local = int(zcs[np.argmin(np.abs(zcs - target))])
                    zc_sample = search_lo + zc_local
                else:
                    # Fallback: no zero-crossing in window → cut at
                    # content_end exactly. Cosine fade still smooths
                    # the transition.
                    zc_sample = content_end

                fade_len = min(int(0.003 * SR_TARGET), zc_sample)  # 3 ms
                if fade_len > 1:
                    # Half-cosine from 1.0 → 0.0 ending at zc_sample.
                    fade = 0.5 * (1.0 + np.cos(
                        np.linspace(0.0, np.pi, fade_len, endpoint=True)))
                    out[zc_sample - fade_len:zc_sample] = (
                        out[zc_sample - fade_len:zc_sample] * fade)
                # Hard-zero past the fade — anything librosa wrote
                # there was zero-padded noise or windowed tail.
                if zc_sample < len(out):
                    out[zc_sample:] = 0.0

        # Project-standard energy match — replaces unconditional peak
        # normalisation so NMF sits at parity loudness with other algorithms.
        return energy_match(out, a, b, env,
                            warnings=self.cfg.warnings, alg_name='NMF')
