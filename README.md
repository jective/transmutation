# Transmutation

Transmutation morphs one sound into another. You load two sounds (or four), choose how they should meet, and it renders a single clip in which the first becomes the second. It reshapes the spectrum of one sound into the other, so the result passes through sounds that neither source contains.

It is an offline renderer for sound design: a desktop app for Mac and Windows, free and open source.

Version 0.95-beta.

## Download

| Download | For |
| --- | --- |
| [Transmutation for Mac](https://downloads.jective.nz/Transmutation-0.95.1-beta-mac.dmg) | Mac with Apple silicon, macOS 15 or later |
| [Transmutation for Windows](https://downloads.jective.nz/Transmutation-0.95.1-beta-setup.exe) | Windows 10 or 11, 64-bit |
| [Sample pack](https://downloads.jective.nz/Transmutation-Sample-Pack-1.0.zip) | Optional: 58 sounds to morph (270 MB) |

The same files, the source archive for this release and the source of the bundled Rubber Band tool are on the [Releases page](https://github.com/jective/transmutation/releases).

**Mac:** open the disk image and drag Transmutation to Applications. The first launch takes around half a minute.

**Windows:** run the installer and launch Transmutation from the Start menu. The installer is not code-signed, so Windows will warn about an unknown publisher; choose "More info", then "Run anyway".

On both, Transmutation opens in its own window. Nothing you load or render leaves your computer.

## What it does

- **Two or four sources.** Morph A into B along a curve you draw, or move between four sounds on an XY pad.
- **Eight engines**, each a different way of getting from one sound to the other:
  - **STFT**: phase vocoder. The general-purpose starting point.
  - **SMS**: sinusoids plus residual, for pitched sounds whose partials should glide.
  - **Formant**: LPC cross-synthesis, where the character of a voice or instrument should carry across.
  - **Transport**: optimal transport, for morphs that should read as motion along the frequency axis.
  - **NMF**: non-negative matrix factorisation, for trading timbre and rhythm between sources.
  - **Granular**: corpus-based grains.
  - **ERB**: psychoacoustic envelope transfer.
  - **Partial**: partial tracking (experimental).
- **Per-source shaping:** gain, pitch, reverse, trim and an envelope for each sound before the morph.
- **Modulation matrix** to move engine parameters over the length of the render.
- **Effects** after the morph.
- **Presets:** factory starting points, plus your own.
- **A wizard** that walks you through a first morph, and a Studio view with everything on one screen.
- **Batch rendering** and an HTTP API for scripting.
- **WAV output.**

The user guide opens from the **?** link in the app, and is in this repository at [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).

## The sample pack

The sample pack is an optional download of sounds to morph: foley recordings, synth and drum sounds made with Jective instruments, and taonga pūoro.

The taonga pūoro recordings are shared with the players' permission. Credit: **Hauora Tira Pūoro**.

## Run from source

You need Python 3.11 or later.

```sh
pip install -r requirements.txt
python3 transmutation.py
```

Pitch shifting uses [Rubber Band](https://breakfastquay.com/rubberband/). The Mac and Windows builds include it. From source, install it yourself (`brew install rubberband` on Mac, `apt install rubberband-cli` on Debian or Ubuntu); without it, pitch shifting falls back to resampling.

## Build the apps

```sh
pip install pyinstaller
python3 build/build.py --dmg        # Mac: dist/Transmutation.app and a disk image
python build/build.py --installer   # Windows: needs Inno Setup 6
```

A build must be made on the platform it is for. See [`build/README.md`](build/README.md).

## Licence

Transmutation is free software under the GNU General Public License, version 3 or later. See [`LICENSE`](LICENSE).

Copyright (C) 2026 Aidan McDonald.

The builds include Rubber Band (GPL) and other open-source components; see [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md). The matching Rubber Band source is on the Releases page beside each build.

## Contact

Transmutation is published by [Jective](https://jective.nz). Questions and bug reports: open an issue here, or write to jective.nz@gmail.com.
