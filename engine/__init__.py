# TRANSMUTATION — audio morph workstation
# Copyright (C) 2026 Aidan McDonald
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE in the repository root for the full GPL-3 text.
"""SPECTRAMORPHH processing engine."""

import os
import sys


# ── Bundled rubberband must reach PATH before engine.morph is imported ──────
# pyrubberband hardcodes `__RUBBERBAND_UTIL = 'rubberband'`
# and shells out via subprocess, so it locates the binary through PATH and
# nothing else — there is no API to point it at a specific file.
#
# THIS LIVES IN THE PACKAGE __init__ ON PURPOSE. engine/morph.py caches the
# lookup at MODULE SCOPE:
#
#     _RUBBERBAND_BIN = shutil.which('rubberband') is not None   # morph.py:60
#
# That evaluates the first time `engine.morph` is imported. Python guarantees
# this __init__ runs before any `engine.<submodule>`, so setting PATH here is
# the only placement that covers every entry point at once — transmutation.py
# and any test or tool that imports `engine.` directly. Putting it in
# transmutation.py instead would fix the app and leave the test suite
# measuring a binary it never sees.
#
# Why it matters: engine/morph.py degrades to a scipy resample fallback when
# the binary is missing, but engine/prematch.py has NO fallback — it logs
# "pitch conform was skipped" and passes the audio through untouched, so Pitch
# Match silently does nothing. Measured: a 220 Hz source asked to meet a 330 Hz
# source at the geometric midpoint (~269 Hz) came back at 220.719 Hz, unmoved.
#
# rubberband.exe loads sndfile.dll from its own directory (Windows resolves an
# exe's own directory first), so the two ride together in vendor/rubberband/.
# That copy of libsndfile is independent of the one the `soundfile` wheel
# bundles for Python; they never meet.
def _add_bundled_rubberband_to_path():
    """Prepend the bundled rubberband dir to PATH. No-op when absent."""
    if getattr(sys, 'frozen', False):
        # PyInstaller onedir puts datas under _internal/, which is what
        # sys._MEIPASS points at — the same base guide.py and presets.py
        # resolve their bundled data from.
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vendor = os.path.join(base, 'vendor', 'rubberband')
    if sys.platform == 'darwin':
        vendor = os.path.join(vendor, 'mac')
    # Prepend rather than append: a redistributable should use the version it
    # was tested against (4.0.0), not whatever a tester happens to have on
    # PATH. Guarded on the file existing, so a source checkout with no vendor/
    # still falls through to a system install (the macOS `brew` case).
    exe = 'rubberband.exe' if os.name == 'nt' else 'rubberband'
    if os.path.isfile(os.path.join(vendor, exe)):
        os.environ['PATH'] = vendor + os.pathsep + os.environ.get('PATH', '')


_add_bundled_rubberband_to_path()


# ── Windows: no console window per subprocess (2026-08-13) ──────────────────
# Owner, watching a Pitch Match render on the beta build: "powershell windows
# spamming everywhere". Not a runaway process — the app doing exactly what it
# was built to do, dozens of times.
#
# `pyrubberband/pyrb.py:70` calls `subprocess.check_call(...)` with no
# `creationflags` and no `startupinfo`. On Windows, a GUI-subsystem parent —
# which PyInstaller `console=False` makes us — spawning a CONSOLE-subsystem
# child causes Windows to allocate a real console window for that child:
# visible, focus-stealing, one per call. And the call is per SEGMENT, not per
# render (`engine/prematch.py` at the segment loop and again on the OLA curve
# path), so a 3-second source strobes the screen.
#
# ⚠ It is in the artifact that already shipped. Latent since rubberband was
# first bundled; nothing about it is new except that somebody finally ran a
# pitch conform on Windows. It is a Win32 subsystem behaviour, identical on
# 3.11 and 3.14, and unrelated to the librosa/3.14 note in requirements.txt.
#
# WHY A Popen PATCH RATHER THAN THE CALL SITE. The offending call is inside a
# third-party package we do not own and should not vendor for one flag — and
# `prematch.py` cannot fix it locally either, because it calls
# `pyrubberband.pitch_shift()`, which constructs the process internally. Every
# subprocess entry point (`run`, `check_call`, `check_output`) goes through
# `Popen`, so one default covers pyrubberband, `transmutation.py`'s
# `git rev-parse`, and its Edge launcher. It suppresses console ALLOCATION
# only: stdout/stderr redirection, captured output and exit codes are
# untouched.
#
# WHY HERE rather than in transmutation.py, where it was first written. This
# module is imported before any `engine.<submodule>` AND before
# transmutation.py's own shell-outs (it imports `engine.config` at line 112;
# `_asset_version()` runs at 271). Crucially it also runs for the TEST SUITE,
# which imports `engine.` directly and would otherwise never exercise the
# guard — a guard nothing runs is a guard nobody notices breaking.
#
# NOT gated on `sys.frozen`: a source run should behave like the build, or the
# path we develop against is not the path we ship.
def _suppress_windows_console_windows():
    """Default every child process to CREATE_NO_WINDOW. No-op off Windows."""
    if sys.platform != 'win32':
        return
    import subprocess
    # Idempotent: engine is reloaded by at least one test, and double-wrapping
    # would nest the patch once per reload.
    if getattr(subprocess.Popen.__init__, '_tm_no_window', False):
        return
    _CREATE_NO_WINDOW = 0x08000000
    _orig = subprocess.Popen.__init__

    def _init(self, *args, **kwargs):
        kwargs['creationflags'] = (kwargs.get('creationflags', 0)
                                   | _CREATE_NO_WINDOW)
        return _orig(self, *args, **kwargs)

    _init._tm_no_window = True
    subprocess.Popen.__init__ = _init


_suppress_windows_console_windows()
