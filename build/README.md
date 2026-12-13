# build/ — PyInstaller bundle for TRANSMUTATION

The version comes from `engine/config.py`. The December 2026 Mac package
targets Apple silicon on macOS 15 or later. The Windows recipe is separate.

## Files

| File | Role |
|---|---|
| `transmutation.spec` | PyInstaller spec. The actual build config. |
| `build.py` | Convenience driver that invokes PyInstaller with the spec. |
| `README.md` | This file. |
| `_work/` | PyInstaller intermediate work files. **Gitignored.** |

The PyInstaller output lands in `dist/transmutation/` at the repo
root (also gitignored).

## Prerequisites

**Build host requirements:**

- Python 3.11+
- PyInstaller 6.0+ — `pip install pyinstaller`
- All runtime dependencies installed — `pip install -r requirements.txt`
- On Mac, keep the executable bit on `vendor/rubberband/mac/rubberband`.
  The soundfile and sounddevice wheels supply libsndfile and PortAudio.

A Mac-on-arm64 environment (Apple Silicon) produces a native arm64
binary. A Mac-on-x86_64 (Intel) produces an x86_64 binary. Cross-
arch builds are not supported; build on the target arch.

## Build

From the repository root:

```bash
python3 build/build.py            # portable folder + Mac .app
python3 build/build.py --dmg      # also wrap into a .dmg installer (macOS)
python3 build/build.py --clean    # clear work dir + dist first
```

Unknown flags are forwarded to PyInstaller (e.g. `--log-level=DEBUG`).

Build time on Apple Silicon M-series: ~60-90 s clean build (the
extra .app BUNDLE step adds ~10 s; the `.dmg` step adds another
~3-5 s after the build completes).

## Outputs

```
dist/
├─ transmutation/                    ← portable onedir folder
│  ├─ transmutation                  ← entry executable (run from terminal)
│  ├─ _internal/                     ← Python runtime + native libs
│  ├─ templates/  static/  presets/  ← bundled data files
│  └─ LICENSE
├─ Transmutation.app/                ← Mac .app bundle (drag to Applications)
│  └─ Contents/
│     ├─ MacOS/transmutation         ← entry exec inside the bundle
│     ├─ Resources/                  ← _internal/ + templates/ + static/ + presets/
│     ├─ Frameworks/                 ← bundled libs
│     ├─ Info.plist                  ← version 0.95.0, bundle ID
│     │                                com.jective.transmutation
│     └─ _CodeSignature/             ← PyInstaller ad-hoc signature
└─ transmutation-v0.95-beta-mac.dmg   ← drag-to-Applications disk image
                                       (only built with --dmg)
```

The portable folder, the .app, and the .dmg are all built from the
same PyInstaller spec. Use whichever fits your distribution channel.

## Distribution

### Installing on Mac

Open the disk image, drag Transmutation to Applications, then eject
the disk image. The app has no Developer ID signature or notarisation.
macOS may block it on first launch.

### Running the portable folder

```bash
./dist/transmutation/transmutation
```

The app opens a local window. Close it to quit. In a terminal,
Ctrl+C stops the server.

## Design notes

### Why onedir, not onefile

Onefile would self-extract the 200+ MB scientific stack to `/tmp` on
every launch. That's slow and fragile under the BLAS bundling issues
ROADMAP_V1.md R6 warns about. Onedir keeps everything in a stable
layout the user can inspect and the OS can mmap quickly.

### Why console=True

Beta phase. Server stdout/stderr is the user's only window into what
the engine is doing. v1.0 will swap to a proper .app bundle with
file-based logging.

### What's in / not in the .app

- **In**: the full bundled Python runtime + scientific stack +
  Flask app + templates + static + factory presets. The .app is
  fully self-contained for everything Python.
- **In** (ad-hoc): PyInstaller's auto-applied ad-hoc code signature.
  This is what lets the binary execute at all on a modern macOS;
  it's NOT a Developer ID signature, so Gatekeeper still warns on
  first launch (see *Distribution* above for the workaround).
- **NOT in**: a custom .icns app icon. The .app uses PyInstaller's
  default icon. Custom icon ships in v1.0 polish.
- **NOT in**: Apple Developer ID code signing or notarization.
  These would suppress the Gatekeeper warning but require the
  $99/year Apple Developer account. Deferred to v1.0.

### Mac audio files

The pitch helper and nine adjacent dylibs live under
`vendor/rubberband/mac/`. These files run independently of Python.
The Mac app includes them together so relative library paths work.
See `THIRD-PARTY-NOTICES.md` for versions and licences. The app and
source ZIP both omit the `samples/` directory.

## Troubleshooting

**ModuleNotFoundError at runtime:** PyInstaller missed a hidden import.
Add the module to `explicit_hidden` in `transmutation.spec` (search
the file for the comment block). Rerun `build.py --clean`.

**Slow first start:** macOS Gatekeeper is verifying the unsigned
binary on first launch. Subsequent launches are fast. Code signing
(deferred to v1.0) eliminates this.

**Browser opens but page is blank:** the bundled `templates/` or
`static/` is missing. Verify the `project_datas` block in the spec.

**`libsndfile` / `portaudio` warning panel:** the system binary is
missing on the build host. Install via `brew install libsndfile`
or `brew install portaudio` and rebuild — soundfile and sounddevice
pick the binary up via their wheel hooks.

## Phase 5 D.1 — Windows + Inno Setup (2026-08-06)

**Built in CI, not on a Windows box.** PyInstaller cannot cross-compile —
a Windows `.exe` must be produced on Windows — so the build runs on a
`windows-latest` GitHub Actions runner against the *same*
`build/transmutation.spec` the macOS build uses.

    Actions tab -> "windows-build" -> Run workflow

Two artifacts drop out, both 30-day retention:

| artifact | what it is |
|---|---|
| `transmutation-windows-installer` | `dist/transmutation-v0.95.0-setup.exe` |
| `transmutation-windows-portable`  | the plain onedir folder |

The portable folder is the diagnostic: if the installer misbehaves on a
tester's machine, "unzip and run the exe" isolates whether the problem is
the app or the packaging.

### The installer is deliberately PER-USER

`engine/presets.py` resolves `PRESET_DIR` from `__file__`, which in a frozen
bundle lands **inside the install tree**, and it both `os.makedirs()` it at
import and writes user presets there on save. Install to `Program Files` and
every preset save raises `PermissionError` for a standard user — the SAVE
button just stops working, with no obvious cause.

The correct fix is for `presets.py` to use a per-user directory the way
`engine/app_settings.py` already does (`%APPDATA%\TRANSMUTATION`).
**`presets.py` is locked-zone and was not touched.** Instead the installer
uses `PrivilegesRequired=lowest` with `DefaultDirName={autopf}`, which
resolves to `%LOCALAPPDATA%\Programs\TRANSMUTATION` — writable, no UAC
prompt, no admin rights. `tests/test_build_packaging.py` pins that pairing,
so raising the privilege level fails a test rather than a tester.

### Secrets

A `.env` file can hold live API keys, and an
installer is a file you hand to someone else. Three independent guards:
the spec raises `SystemExit` if a `.env` (or a directory containing one)
reaches `project_datas`; the workflow refuses to build if a `.env` is in the
workspace at all; and the built installer is scanned for the key names before
upload. The spec guard is exercised in both directions by the test module —
a guard never seen to fail is not a guard.

### rubberband — the owner's build HAS it; the CI path does not

⚠ **Corrected 2026-08-08 by the owner: rubberband IS bundled in his Windows
build.** This section previously said it was missing, full stop, which was true
of the CI artifact and false of the thing actually shipped. Two separate facts,
and they had been collapsed into one:

- **The owner's Windows build includes rubberband**, bundled on his own machine.
  Pitch shift is full quality there.
- **`.github/workflows/windows-build.yml` does not fetch it** — grep the
  workflow: the only `choco install` is Inno Setup. So an artifact produced by
  the CI is NOT the same artifact as the owner's local build, and anyone
  building that way gets the resample fallback. If the CI is ever the release
  path, that gap has to close first.

Bundling it means shipping a third-party binary in a redistributable and wants
a deliberate decision about provenance and licence — which is why it is not an
unattended CI download.

⚠ This section also said pitch shift "**silently** degrades". It does not.
`engine/morph.py` emits an explicit render warning — *"Pitch: rubberband binary
missing; using resample fallback"* when the binary is absent, and *"Pitch:
pyrubberband missing; using resample fallback"* when the wrapper is. The
degradation is real (lower quality, and the resample path alters length) but it
is disclosed, which is the difference between a caveat and a defect. Same
comment-versus-code class as the 2026-08-08 audit's F1.
- portaudio and libsndfile need nothing: both ride along in the
  `sounddevice` / `soundfile` wheels on Windows.
- No icon (PyInstaller's generic one), and no code signing — testers will see
  SmartScreen's "unrecognised app" warning and must click *More info -> Run
  anyway*. Signing is deferred to v1.0 and needs a paid certificate.
