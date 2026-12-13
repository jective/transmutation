# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""
TRANSMUTATION — Engine Configuration  v0.7
All runtime-tunable constants in one place.
Override any value by setting the corresponding environment variable
before launching the server.

Example (PowerShell):
    $env:MAX_WORKERS = "16"
    $env:SR_TARGET   = "48000"
    python transmutation.py
"""
import os

# ── BLAS / OpenMP thread counts ────────────────────────────────────────────────
# Pin thread environment variables to prevent runtime contention and deadlock.
# Pin OMP to 1 to disable its internal parallelism (avoiding conflict with
# OpenBLAS) and cap OpenBLAS at 4 threads. These MUST be set before numpy/scipy/
# sklearn are imported anywhere.
os.environ.setdefault('OMP_NUM_THREADS',       '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS',  '4')
os.environ.setdefault('MKL_NUM_THREADS',       '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS',   '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')

# ── OLA / LPC pool size ───────────────────────────────────────────────────────
# Owner report 2026-08-06 ("app got laggy… would it not be the same efficiency
# with fewer workers not colliding?"). It was, and he was right.
#
# The old default was a flat 32 on every machine. MEASURED on an 8-core Apple
# Silicon MacBook Air — TRUE 4-way, 10 s, four owner sources, 3 reps, best of.
#
# Initial measurements (2026-08-06), with the default grid at 16384/4:
#
#   engine     FFT/ov    1w     2w     4w     8w    16w    32w   best vs 32
#   transport  16384/4  0.52   0.35   0.26   0.26   0.27   0.28   4w  +6%
#   formant    16384/4  1.95   1.14   0.88   0.84   0.88   0.90   8w  +8%
#   formant     2048/4  3.04   2.73   3.43   3.90   4.31   4.12   2w +51%
#
# The original cap was min(8, cpu). A second sweep measured the grid
# the app ACTUALLY runs on now — the owner's 4096/8 default, hop 512:
#
#   engine     FFT/ov    1w     2w     4w     8w    16w    32w   best vs 8w
#   transport   4096/8  1.02   0.74   0.68   0.82   0.86   0.88   4w +20.5%
#   formant     4096/8  4.33   2.93   2.96   3.88   3.99   4.16   2w +32.4%
#
# ⚠ THE ORIGINAL CAP WAS WRONG FOR THIS GRID.
# 4096/8 has the SAME HOP (512) as the pathological 2048/4 row, where 8
# workers was already the wrong side of the knee. Shipping 8 cost 20-32% of
# every render at the default. The cap is now 4.
#
# WHY 4 AND NOT 2 — 4 is the only number that is good at BOTH grids. It is the
# outright winner for transport at each, and within 1.0% (4096/8) and 4.8%
# (16384/4) for formant. 2 is 30-35% off at 16384/4, so it overfits the
# current default and would rot the moment a user picks a coarser grid.
#
# The pool still EARNS its keep — one worker is 46-48% slower than 4 here, so
# this is not "threading was always pointless". It saturates early and then
# goes backwards, and it has never once wanted 32. Peak RSS climbs with the
# count too (336 -> 364 MB transport, 407 -> 432 MB formant) for that privilege.
#
# The mechanism is GIL CONTENTION, not dispatch overhead — dispatch count is
# worker-INDEPENDENT and so cannot explain a worker-dependent curve (measured
# 2.5 us/task, flat, 0.05% of the render). The true optimum is therefore
# grid-dependent, and no static number expresses it; sizing the pool per
# frame-cost would, and that lives in engine/algorithms/base.py,
# outside the worker-count settings here.
#
# ⚠ SINGLE-MACHINE CAVEAT: both rounds are one 8-core box. Because the binding
# constraint is the GIL rather than cores, the knee is not expected to move
# much with core count — but that is reasoning, not measurement. Re-run
# the worker-count sweep on any machine that
# disagrees, and STATE THE GRID. The first sweep showed that testing at
# the wrong operating point yields a confident, plausible, wrong answer.
#
# Output is BIT-IDENTICAL at every worker count tested (2 engines x 6 counts x
# 3 grids, sha256 over the rendered samples) — `_ola()` collects futures in
# submission order, so the accumulation is not race-dependent. This changes
# speed and memory only. It cannot change what anything sounds like.
_cpu = os.cpu_count() or 4
_nw = os.environ.get('MAX_WORKERS') or str(max(2, min(4, _cpu)))

# ⚠ NUMBA_NUM_THREADS WAS DELETED HERE (2026-08-06). It did nothing.
#
# It used to be set to `_nw`, so MAX_WORKERS silently set numba's JIT width as
# well — one number, two unrelated layers, nothing at either site saying so.
# Decoupling it prompted the obvious next question, which nobody had asked in
# the years it sat here: what reads it?
#
# Nothing does. A numba thread count only applies to kernels compiled with
# `parallel=True` (i.e. `prange`), or to `@guvectorize(target='parallel')`.
# Swept across the whole of site-packages at 2f79e49, numba's own tree
# excluded:
#
#   librosa  parallel=True: NONE   prange: NONE   target='parallel': NONE
#   soxr     none of the above
#   sklearn  prange exists but is CYTHON, governed by OMP_NUM_THREADS,
#            which is pinned to 1 eleven lines above
#   resampy  NOT INSTALLED — the one common audio dep that does ship
#            parallel numba kernels
#
# librosa's single real `@guvectorize` (core/audio.py `_zc_wrapper`) has no
# `target=`, so it defaults to `cpu` and is single-threaded; its other
# `@vectorize` decorators are numpy's, not numba's. Everything else in librosa
# is plain `@jit(nopython=True, cache=True)`.
#
# So the variable sized a thread pool that is never launched — and numba's
# workqueue layer only spawns those threads on the first parallel-kernel call,
# so it did not even cost idle threads. A knob that does nothing is worse than
# a knob with a bad default: it invites exactly the reasoning that produced the
# MAX_WORKERS coupling in the first place. Deleted rather than tuned.
#
# ⚠ IF YOU LIFT THE `librosa>=0.10,<0.11` PIN in requirements.txt, re-run that
#   sweep before trusting this comment — a future librosa could introduce
#   parallel kernels, at which point numba's default (all cores) applies and
#   may want capping. The pin carries a matching note.
#
# NUMBA_CACHE_DIR below is UNAFFECTED and is load-bearing — see its comment.

# Numba JIT cache directory. librosa's numba-jitted kernels (used by NMF,
# transient/onset detection, and the HPSS/CQT morph algorithms) try to write
# a compilation cache next to their source by default; on a read-only or
# non-standard install tree that raises a numba cache-locator error at first
# render and takes the whole algorithm down (no fallback in HPSS/CQT, unlike
# the catch-and-fallback paths in transients.py / nmf.py). Pin the cache to a
# writable temp dir so librosa renders survive a read-only package tree.
# numba reads this env var at `import numba` time, and numba is pulled in by
# `import librosa`, so this MUST be set before any librosa import — which it
# is: engine.config is imported before numpy/librosa everywhere (and the new
# algorithm modules import engine.config/base before `import librosa`).
import tempfile  # noqa: E402
os.environ.setdefault(
    'NUMBA_CACHE_DIR',
    os.path.join(tempfile.gettempdir(), 'transmutation_numba_cache'))

# ── Release identity ───────────────────────────────────────────────────────────
# Owner ruling 2026-08-11: the beta is 0.95. Until this line existed the app
# shipped NO version anywhere — not on screen, not in a tag, not in a header —
# so a bug report could not say which build it came from, and neither could a
# preset. This is the single source of truth; the top bar and the user guide
# both read it, and a test pins them together so a release cannot ship with
# three different numbers on it.
#
# NOT the same thing as the preset schema version (app_settings.SCHEMA_VERSION)
# or the docs' own revision — those move on their own schedules.
APP_VERSION = '0.95.1-beta'

# ── Audio constants ────────────────────────────────────────────────────────────
SR_TARGET   = int(os.environ.get('SR_TARGET',  '44100'))   # target sample-rate
MIN_FRAMES  = int(os.environ.get('MIN_FRAMES', '4'))       # minimum OLA frames

# ── Analysis grid defaults ─────────────────────────────────────────────────────
# The cold-start FFT / overlap. Owner decision 2026-08-06 (was 16384 / 4x) —
# the rationale is recorded in full at ui_state._make_default_state.
#
# ⚠ These live HERE, not next to the state dict, because they had been restated
# as literals in six places: _make_default_state plus five `state.get('fft',
# 16384)` / `state.get('overlap', 4)` fallbacks across ui_state and
# render_estimate. Those fallbacks fire when a state dict is missing the key,
# and at the old values a dict that fell through would have been ESTIMATED at
# 16384/4 while being RENDERED at 4096/8 — the estimator and the engine
# disagreeing about the grid, silently. One constant, read everywhere; see the
# project rule about deriving from a source of truth rather than restating it.
#
# ⚠ These are SAMPLE-RATE DEPENDENT. Every perceptual figure behind the choice
# (93 ms window, 11.6 ms hop, 10.8 Hz bins) is quoted at 44.1 k. If SR_TARGET is
# raised, hold the window TIME constant, not the bin count: DEFAULT_FFT should
# scale with SR_TARGET, not stay put.
DEFAULT_FFT     = 4096
DEFAULT_OVERLAP = 8

# ── Thread pool ────────────────────────────────────────────────────────────────
MAX_WORKERS = int(_nw)                                     # OLA + LPC pool size

# ── OLA normalization ──────────────────────────────────────────────────────────
# norm_floor = sum(win²) / hop * NORM_FLOOR_FACTOR
#
# 2026-08-18: the silent WOLA pre-roll is gone — it added
# window support to the normaliser without adding signal, giving every
# render a measured 50-180 ms fade-in (A=B transparency 0.003 in the first
# block). The head now divides by its TRUE partial window support, which is
# exact for frames that are window-shaped (STFT/TRANSPORT/FMT/SMS measure
# 1.00 from sample 1).
#
# The floor is NOT a pure epsilon, deliberately: an engine whose frame
# content deviates from the window shape (ERB's envelope/excitation
# round-trip carries ~6% broadband error) has that deviation amplified by
# 1/w toward the head, and with an epsilon floor ERB measured an 11x click
# in the first 3 ms. 1e-5 is the measured compromise: reconstruction is
# exact wherever support >= 1e-5 of full (everything past ~1.5 ms at the
# default FFT), the residual head ramp is confined to under ~2 ms, and the
# worst engine's head overshoot is bounded at ~+3 dB for a few ms instead
# of 11x. Sweep recorded in CHANGELOG 2026-08-18.
NORM_FLOOR_FACTOR = float(os.environ.get('NORM_FLOOR_FACTOR', '1e-5'))
