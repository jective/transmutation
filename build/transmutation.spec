# -*- mode: python ; coding: utf-8 -*-
#
# Desktop bundle for macOS and Windows.
#
# Build:    python3 build/build.py
# Run:      ./dist/transmutation/transmutation
#
# Output layout (PyInstaller onedir):
#   dist/transmutation/
#     transmutation                ← entry executable
#     _internal/                   ← Python runtime + native libs
#     templates/  static/  presets/  ← bundled data files
#
# Onedir was chosen over onefile because the heavy scientific stack
# (numpy / scipy / librosa / numba / sklearn) self-extracting on
# every launch would be slow. The BLAS bundling quirks
# are easier to diagnose without the temp-dir
# indirection. See build/README.md for the full reasoning.

from PyInstaller.utils.hooks import collect_all, copy_metadata
from pathlib import Path
import os
import sys


# SPECPATH is the directory containing this .spec file (PyInstaller
# provides it as a global at exec time). Repo root is one level up.
ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))


# ── Heavy library collection ────────────────────────────────────
# All scientific-stack collections use collect_all (submodules +
# data files + binaries) because PyInstaller 6.2.0's bundled hooks
# don't fully cover the post-2.0 numpy reorg (numpy._core.*) and
# scipy 1.17's lazy-loaded ufunc shims. Discovered the hard way
# on the first build attempt: bundle exec died with
# "No module named 'numpy._core._exceptions'" because the built-in
# numpy hook still expected the 1.x layout. collect_all is the
# blunt-but-reliable fix.
numpy_datas,   numpy_binaries,   numpy_hidden   = collect_all('numpy')
scipy_datas,   scipy_binaries,   scipy_hidden   = collect_all('scipy')
sklearn_datas, sklearn_binaries, sklearn_hidden = collect_all('sklearn')

# librosa lazy-loads many submodules + ships its own sample data
# (decode fallbacks, example audio).
librosa_datas, librosa_binaries, librosa_hidden = collect_all('librosa')

# numba is the LLVM JIT engine librosa uses for inner loops. Its
# bundled binaries are platform-specific and need to ride along.
numba_datas, numba_binaries, numba_hidden = collect_all('numba')

# PyWavelets — the WAV morph algorithm imports it as `pywt`.
pywt_datas, pywt_binaries, pywt_hidden = collect_all('pywt')

# pywebview — the native desktop window. Its backends are selected at
# RUNTIME by import, which is exactly the pattern PyInstaller's static analysis
# cannot see, so collect_all is required rather than merely tidy. On Windows
# the EdgeChromium backend goes through pythonnet (`clr`), which brings its own
# runtime assemblies along.
#
# Wrapped in try/except because pywebview is OPTIONAL: transmutation.py falls
# back to an Edge `--app=` window and then to a browser tab. A build host
# without it should produce a working app that merely lacks the native window,
# not a spec that dies at import.
try:
    webview_datas, webview_binaries, webview_hidden = collect_all('webview')
except Exception:
    webview_datas, webview_binaries, webview_hidden = [], [], []
try:
    _clr_datas, _clr_binaries, _clr_hidden = collect_all('clr_loader')
except Exception:
    _clr_datas, _clr_binaries, _clr_hidden = [], [], []
webview_datas += _clr_datas
webview_binaries += _clr_binaries
webview_hidden += _clr_hidden

# Smaller / pure-Python deps — explicit hidden imports as a
# belt-and-braces guard against PyInstaller missing something.
explicit_hidden = [
    'soundfile',           # libsndfile bindings (audio file IO)
    'sounddevice',         # PortAudio bindings (Device Out playback)
    'pyloudnorm',          # LUFS meter (morph.py prep)
    'pyrubberband',        # rubberband CLI wrapper (pitch shift)
]

all_hidden = (
    numpy_hidden
    + scipy_hidden
    + sklearn_hidden
    + librosa_hidden
    + numba_hidden
    + pywt_hidden
    + webview_hidden
    + explicit_hidden
)

all_datas_extra = (
    numpy_datas + scipy_datas + sklearn_datas
    + librosa_datas + numba_datas + pywt_datas + webview_datas
)

all_binaries_extra = (
    numpy_binaries + scipy_binaries + sklearn_binaries
    + librosa_binaries + numba_binaries + pywt_binaries + webview_binaries
)


# ── Bundled data files ──────────────────────────────────────────
# Flask reads templates and static via paths resolved relative to
# the app entrypoint. PyInstaller's bundle puts them inside the
# onedir tree at the same relative locations.
project_datas = [
    # (source-on-host, destination-in-bundle)
    (os.path.join(ROOT, 'templates'),                    'templates'),
    (os.path.join(ROOT, 'static'),                       'static'),
    # presets/factory/ — shipped EMPTY by owner ruling (f3f2d5e). The directory
    # is bundled anyway so the app has somewhere to look; the feature is whole
    # and the corpus is being authored separately.
    #
    # ⚠ `presets/init.json` was listed here until 2026-08-11 and had been
    # DELETED by f3f2d5e three days earlier along with every other preset.
    # PyInstaller raises on a datas source that does not exist — "Unable to
    # find … when adding binary and data files" — so the Windows build was
    # broken at its first step and nobody had run it since. See
    # tests/test_installer_version_2026_08_11.py::TheSpecOnlyBundlesFilesThatExist,
    # which reads THIS list and stats every entry.
    (os.path.join(ROOT, 'presets', 'factory'),           'presets/factory'),
    # docs/USER_GUIDE.md — READ AT RUNTIME by engine/guide.py, which resolves
    # it as <engine's parent>/docs/USER_GUIDE.md and serves GET /guide from it.
    # Added 2026-08-11, one day after that route shipped: without it the frozen
    # app fails SILENTLY rather than loudly, because guide_html() swallows the
    # OSError and returns (None, []) — so the top-bar "?" opens a blank page in
    # every distributed build while working perfectly from a checkout.
    (os.path.join(ROOT, 'docs', 'USER_GUIDE.md'),        'docs'),
    # LICENSE — GPL-3 compliance.
    (os.path.join(ROOT, 'LICENSE'),                       '.'),
    # THIRD-PARTY-NOTICES.md — what else is in the bundle and under what terms.
    # The font OFL texts and rubberband's COPYING.txt ship beside the files they
    # cover (static/vendor/fonts/, vendor/rubberband/), and the Python stack
    # carries its own .dist-info licences; this is the index that says where.
    # It also records the GPL corresponding-source obligation rubberband brings.
    (os.path.join(ROOT, 'THIRD-PARTY-NOTICES.md'),        '.'),
]


# Keep the Windows CLI beside its DLL. The Mac CLI has its own library set.
_rb_dir = os.path.join(ROOT, 'vendor', 'rubberband')
if os.path.isdir(_rb_dir):
    for _name in ('COPYING.txt', 'README.txt'):
        project_datas.append((os.path.join(_rb_dir, _name), 'vendor/rubberband'))
    if sys.platform == 'win32':
        for _name in ('rubberband.exe', 'sndfile.dll'):
            project_datas.append((os.path.join(_rb_dir, _name), 'vendor/rubberband'))
if sys.platform == 'darwin':
    _mac_dir = os.path.join(_rb_dir, 'mac')
    _helper = Path(_mac_dir, 'rubberband')
    if not _helper.is_file() or not os.access(_helper, os.X_OK):
        raise SystemExit('Missing executable vendor/rubberband/mac/rubberband')
    # Some transitive dependencies are optional. Keep licence texts when
    # installed without making optional modules build prerequisites.
    from importlib.metadata import PackageNotFoundError
    for _dist in ('sounddevice', 'soundfile', 'pyrubberband', 'pyloudnorm',
                  'llvmlite', 'soxr', 'pyobjc-core', 'pyobjc-framework-Cocoa',
                  'pyobjc-framework-WebKit', 'cffi', 'charset-normalizer',
                  'Brotli', 'msgpack', 'PyYAML'):
        try:
            all_datas_extra += copy_metadata(_dist)
        except PackageNotFoundError:
            pass
    import sysconfig
    all_datas_extra.append((os.path.join(sysconfig.get_path('stdlib'), 'LICENSE.txt'),
                            'python-license'))

# No distribution permissions are recorded for the samples/ corpus.


# ── .env must never leave this machine ──────────────────────────────────────
# The repo's .env holds live API keys.
# It is gitignored and is not listed above, so today it cannot be bundled —
# but "today it isn't in the list" is a hope, not a guarantee, and the thing
# being produced here is a file that gets SENT TO SOMEONE ELSE. One careless
# `(ROOT, '.')` in project_datas would ship the owner's keys to a tester.
# Fail the BUILD, loudly, rather than discover it after distribution.
for _src, _dest in project_datas:
    _low = os.path.basename(_src).lower()
    if _low == '.env' or _low.startswith('.env.'):
        raise SystemExit(
            'REFUSING TO BUILD: %s is in project_datas. The bundle would '
            'contain live API keys.' % _src)
    if os.path.isdir(_src) and os.path.exists(os.path.join(_src, '.env')):
        raise SystemExit(
            'REFUSING TO BUILD: %s contains a .env and is bundled whole. '
            'Narrow the entry or move the .env.' % _src)


# ── App icon ────────────────────────────────────────────────────
# Resolved once here so EXE() below stays a plain assignment. Guarded on the
# file existing so a tree without the generated .ico still builds (with the
# generic icon) rather than dying at the last step of a 60-second bundle.
_ICON = os.path.join(SPECPATH, 'transmutation.ico')
if sys.platform != 'win32' or not os.path.isfile(_ICON):
    _ICON = None

# Windows gets the windowed app exe + a console twin; every other platform
# keeps the single console binary it had before this pass.
_WINDOWED = (sys.platform == 'win32')


# ── Analysis ────────────────────────────────────────────────────
a = Analysis(
    [os.path.join(ROOT, 'transmutation.py')],
    pathex=[ROOT],
    binaries=all_binaries_extra,
    datas=all_datas_extra + project_datas,
    hiddenimports=all_hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # Test surface — not needed at runtime.
        'tests',
        'sprints',
        # Archived legacy frontend — Bucket D moved these out of the
        # live tree but the directory survives for historical ref.
        'archive',
        # Heavy ML libs the project doesn't use. Excluding them
        # explicitly stops PyInstaller from probing or bundling
        # them if they happen to be installed in the dev env.
        'tensorflow',
        'torch',
        'keras',
        'jax',
        # Only used by optional image datasets and plotting backends.
        *(['PIL'] if sys.platform == 'darwin' else []),
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)


if sys.platform == 'darwin':
    # pywebview collects its Windows runtimes even on Mac. SciPy includes
    # WAV test fixtures. Neither belongs in this distribution.
    a.datas = [item for item in a.datas
               if not item[0].startswith(('webview/lib/', 'scipy/io/tests/data/'))]
    # Already relocated for both CPUs. Collect after Analysis so PyInstaller
    # preserves the helper's slices, executable mode and sibling lookup paths.
    for _path in sorted(Path(_mac_dir).iterdir()):
        if _path.name == 'rubberband' or _path.suffix in ('.dylib', '.txt'):
            a.datas.append(('vendor/rubberband/mac/' + _path.name, str(_path), 'DATA'))


# ── PYZ (the compressed Python bytecode archive) ────────────────
pyz = PYZ(a.pure, a.zipped_data)


# ── EXE (the bootloader + entry stub) ───────────────────────────
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='transmutation',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # console=True keeps stdout/stderr attached to the launching
    # terminal during the beta-debug phase. Set to False for v1.0
    # when we ship a proper .app bundle with bundled logging.
    # WINDOWED on Windows: launching the app should not
    # throw up a terminal. Gated on win32 so the macOS build, which this pass
    # could not test, keeps the exact behaviour it had.
    #
    # This flip is only safe because transmutation.py now sets up windowed
    # stdio at import: PyInstaller leaves sys.stdout/sys.stderr as None in a
    # windowed build, and the old `sys.stdout.buffer` line turned that into an
    # AttributeError before the app ran — a exe that launched and did nothing.
    # Output goes to %APPDATA%\TRANSMUTATION\transmutation.log instead, and
    # transmutation-debug.exe below is the console build.
    #
    # disable_windowed_traceback stays False deliberately: with no console, a
    # crash dialog is the only thing standing between a tester and "it just
    # doesn't start".
    console=not _WINDOWED,
    disable_windowed_traceback=False,
    # The "Seam" mark (logos/), generated into build/transmutation.ico as a
    # 7-size .ico (16/24/32/48/64/128/256) so Windows picks the right one per
    # context instead of scaling a single bitmap: 16 tab/tray, 32 taskbar and
    # desktop, 48 large icons, 256 Explorer preview.
    #
    # Windows-only. PyInstaller wants .icns on macOS and errors on an .ico, so
    # the macOS build keeps the generic icon until an .icns is authored — see
    # the BUNDLE block at the foot of this file.
    #
    # Regenerate from logos/assets/seam-icon-dark-512.png with Pillow if the
    # mark changes; the .ico is a build input, not hand-edited art.
    icon=(_ICON if _ICON else None),
    # target_arch=None means match host arch — arm64 on Apple
    # Silicon Macs, x86_64 on Intel Macs / Windows / Linux.
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)


# ── Debug twin (Windows only) ──────────────────
# The console build of the SAME app, from the SAME Analysis.
#
# ⚠ COST, MEASURED (this comment first estimated "~1-2 MB" and was wrong by a
# factor of twenty). Sharing `a` and `pyz` avoids a second copy of the 370 MB
# scientific stack — that part holds, the binaries live once in COLLECT — but
# each EXE embeds its OWN copy of the PYZ, so the twin is a near-full-size
# 36 MB executable, not a bare bootloader:
#
#     dist tree   371 MB -> 406 MB      (+35 MB)
#     installer   107.9  -> 141.9 MiB   (+34 MB, ~31%)
#
# Keep it only if that is worth paying on every download. The zero-cost
# alternative is to drop this twin and have the windowed exe call
# kernel32.AllocConsole() behind a --debug flag, which buys the same live
# console out of one binary; the log file at
# %APPDATA%\TRANSMUTATION\transmutation.log already covers the after-the-fact
# case either way.
#
# RESOLVED: the twin is gone. console=False is still not a one-way door — the
# live console now comes from `transmutation.exe --debug`, which calls
# kernel32.AllocConsole() at startup (see _attach_debug_console in
# transmutation.py). Same banner, same werkzeug log, same tracebacks, out of
# ONE binary at no size cost. The installer's debug shortcut is this same exe
# with the flag, and anything missed live is in
# %APPDATA%\TRANSMUTATION\transmutation.log regardless.


# ── COLLECT (the onedir output assembly) ────────────────────────
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='transmutation',
)


# ── Mac .app bundle ──────────────────
# Owner wanted a proper Mac installer for the beta. PyInstaller can
# wrap the onedir COLLECT output into a .app via BUNDLE(). The .app
# lands at dist/Transmutation.app/ alongside the plain dist/transmutation/
# folder. build/build.py --dmg then wraps it in a .dmg with the
# conventional drag-to-Applications UX.
#
# PyInstaller uses its default local ad-hoc signature. No Developer ID
# or notarisation is configured.
if sys.platform == 'darwin':
    sys.path.insert(0, SPECPATH)
    from build import APP_VERSION, iss_numeric
    _mac_version = iss_numeric(APP_VERSION)
    app = BUNDLE(
        coll,
        name='Transmutation.app',
        # No .icns icon for the beta — defaulting to PyInstaller's
        # generic icon. Custom icon ships in v1.0 polish.
        icon=(os.path.join(SPECPATH, 'transmutation.icns')
              if os.path.isfile(os.path.join(SPECPATH, 'transmutation.icns')) else None),
        bundle_identifier='com.jective.transmutation',
        version=_mac_version,
        info_plist={
            'CFBundleShortVersionString': _mac_version,
            'CFBundleVersion':             _mac_version,
            'CFBundleGetInfoString':       'TRANSMUTATION v' + APP_VERSION,
            'NSHighResolutionCapable':     True,
            # LSBackgroundOnly=False — this is a foreground app (it
            # opens a Flask server + a browser tab; we want the icon
            # to appear in the Dock).
            'LSBackgroundOnly':            False,
            # The bundled codec libraries target macOS 15.
            'LSMinimumSystemVersion':      '15.0',
            'NSHumanReadableCopyright':    'Copyright (C) 2026 Aidan McDonald · GPL-3.0',
        },
    )
