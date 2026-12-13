# TRANSMUTATION

**Spectral audio morphing — user guide**

Version 0.95.1-beta · Copyright (C) 2026 Aidan McDonald · GPL-3.0-or-later

---

TRANSMUTATION is an offline renderer. It rewards exploration and contains a
wide and deep variety of algorithms and shaping tools — many of which aren't
possible in real time without dedicated hardware. That doesn't mean the output
is therefore better — but hopefully you'll find some tonal, timbral or temporal
sonic shapes here that feel unfamiliar, in a familiar way. Enjoy.

---

## What it does

It morphs two (or four) sounds into each other in the spectral domain. Not a
crossfade — an actual reshaping of one spectrum into another.

There's no timeline, no MIDI, no multitrack. You load sounds, choose how they
should meet, and get back one clip.

The guide is in two parts. **Part One** gets you rendering. **Part Two** is
the reference — what each engine actually does to a spectrum, every parameter,
the JSON, and the HTTP API. Skip between them freely; nothing in Part Two is
required reading.

---

# Part One — Getting started

## Installing

**On Mac** open the disk image and drag Transmutation to Applications.
Launch it from Applications. This edition requires Apple silicon and macOS 15
or later. Rubber Band, libsndfile and PortAudio are included.

**On Windows** run the installer, then launch TRANSMUTATION from the Start menu.
On both, it opens in its own window.

**From source:**

```
git clone <repository-url>
cd transmutation
pip install -r requirements.txt
python3 transmutation.py
```

It opens in its own window. If it can't, it opens in your browser at the
address it prints, normally `http://localhost:5001`.

If your source checkout lacks Rubber Band, install it with
`brew install rubberband` on Mac or `apt install rubberband-cli` on Debian.
Without it, pitch shifting falls back to resampling and Pitch Match can skip
pitch adjustment.

## Your first morph — the Wizard

**✦ WIZARD** in the top bar is the quickest way in. Five steps, same engine as
everything else, fewer controls.

1. **Sources** — load A and B (drag and drop, or browse; WAV/AIFF/FLAC/MP3/OGG).
   **MATCH LOUDNESS** evens out their levels first.
2. **Character** — five starting points: Fusion (Transport), Layered (NMF),
   Classic (STFT), Vocal (Formant), Grains (Granular). Each sets an engine and
   some sensible parameters. Change anything later in the Studio.
3. **Shape** — draw how the morph travels from A to B over time. Five presets
   if you'd rather not draw: Ramp ↗, Ramp ↘, Swell ↗, Decay ↘, Static —. A
   **DETAIL** chip (Draft / Balanced / High) sets render resolution without
   making you think about FFT sizes.
4. **Render** — **▶ RENDER THE MORPH** computes Stage 1, the morph itself, no
   effects. Have a listen.
5. **Effects** — pick a treatment (Dry, Space, Warm, Motion, Deep) and
   **▶ RENDER WITH EFFECTS**. Save the WAV from here.

**BATCH**, also under the Wizard, does all that across 2–10 files: it proposes
pairs and an engine for each, applies one shape to the lot, and hands back a
ZIP with a manifest.

## The Studio

**⇱ STUDIO** gives you everything, in four fixed columns. Nothing to switch
between — it's all on one screen.

**Column 1 — Sources.** Four slots, A to D. Drop a file on any card. Each has
gain, pitch, reverse, trim (drag the waveform handles) and an ADSR envelope.
Underneath: **Level Match**, which balances loudness across every active
source, and **Analyze**, which listens to the pair and suggests an
FFT/overlap/engine starting point. Analyze is 2-way only — its logic compares
two things by nature.

**Column 2 — Algorithm and Engine.** Pick one of eight engines from the row of
chips. Three of them (NMF, Granular, Partial) are tinted, because they build
their own internal representation rather than working on a shared FFT grid.
Below the picker are that engine's parameters, then the motion canvas — a
curve in 2-way, an XY pad in 4-way — and four toggles: AGC, Transient Aware,
Onset Align and Freq Follow. AGC and Freq Follow are 2-way only.

**Column 3 — Modulation and Effects.** The modulation matrix on top: route a
source's envelope, an LFO or a drawn ADSR to any morph or effects parameter.
Below it, the effects chain — up to six types, click a row to edit it in place.

**Column 4 — Workflow and Output.** Render estimate, the FFT/overlap/length
controls, and the output card: waveform, play, save, and once you've rendered
effects, a wet/dry slider that auditions instantly and only bakes in when you
save.

Rendering is two steps: **RENDER STAGE 1** for the morph, then **RENDER FX**
for the chain on top. There's no quality preset — you set FFT and overlap
yourself, and a small badge next to each tells you whether the current engine
actually cares about that number.

**2-way and 4-way** is a top-bar toggle. In 4-way you also get a choice
between a true one-pass four-corner morph and the older two-stage cascade.
Five of the eight engines can do the true pass; the rest use the cascade
whatever the toggle says, and tell you so.

## Saving

A preset is a JSON snapshot of every parameter — engine, curve, modulation,
effects, source settings. Everything except the audio. Name it in the top bar,
hit **SAVE**, reload from the dropdown with **LOAD**. **↥/↧** export and import
the file directly.

Because audio isn't embedded, sharing a setup means sending the preset *and*
the source files. The recipient drops the audio in first, then loads the
preset.

---

# Part Two — Reference

What each engine does to a spectrum, every parameter, the JSON, the API. Each
section stands alone.

## 1. The render pipeline

Two stages, and it matters which one a control lives in.

**Stage 1 — source prep and the morph:**

- Resample to the internal 44.1 kHz target if needed.
- Trim (handles snap to the nearest zero-crossing, so no clicks).
- Peak limit to ≤1.0. This is a safety clamp, not a loudness normalizer —
  there's no hidden LUFS matching. What you hear in the source preview is what
  the render gets, gain knob included. If you want levels matched, that's an
  explicit choice: Level Match, the Analyze warning, or AGC.
- Source gain (−60 to +12 dB).
- Envelope followers, the AGC reference and any Conform analysis are all
  measured *here* — on natural dynamics, before pitch and ADSR.
- The engine renders the morph.

**Stage 2 — pitch, reverse, ADSR, effects:**

- Pitch shift (rubberband, or a length-preserving resample fallback).
- Reverse.
- The per-source ADSR.
- The effects chain, if you've rendered it.

So gain is early and pitch/reverse/ADSR are late, and anything that *measures*
a source measures the Stage-1 signal. That's deliberate: it keeps a route
driven by "Source A's loudness" meaningful even when A also has a steep fade
on it.

## 2. Global settings

| Setting | Values | Default | What it does |
|---|---|---|---|
| FFT | 2048 … 131072 | 4096 | Analysis window in samples. Bigger = sharper in frequency, blunter in time. 16384 is about 372 ms at 44.1 kHz — good for melodic material. Drop to 4096 or below for percussive. |
| OVERLAP | 2× / 4× / 8× / 16× / 32× | 8× | Hop = FFT ÷ OVERLAP. More overlap smooths the interpolation and costs CPU. |
| LENGTH | 0.05–60.0 s | 2.0 s, then follows the shortest active source | Render duration. Longer sources are truncated, shorter ones aren't looped. Edit it by hand once and the auto-follow stops. |
| CHANNELS | 2 or 4 | 2 | 4-way brings in C and D and swaps the curve for an XY pad. |

Each engine's panel shows a badge for how it treats those numbers:

- **(no badge)** — reads FFT and overlap as set.
- **⇥ N** — caps its own internal analysis at N regardless of the global
  setting. NMF does this.
- **—** — output doesn't depend on FFT or overlap at all. Granular is
  bit-identical across the whole range.
- **⚠** — heavy setting, noticeably slower.
- **🐌** — very heavy.

## 3. Sources

| Control | Range | Default | Notes |
|---|---|---|---|
| Gain | −60 to +12 dB | 0 dB | Stage 1. −60 is a true mute. |
| Pitch | ±2400 cents | 0 | Rubberband when available; otherwise a length-preserving resample, with a one-time warning. |
| Reverse | on/off | off | Stage 2, after pitch, before ADSR. |
| Trim | two handles | full | Snapped to the nearest zero-crossing. |
| ADSR | A/D/S/R + two tension knobs | zero | Stage 2, last. Times are seconds of source time played 1:1 — a 0.4 s attack takes 0.4 s whatever the render length. |

**Level Match** (MATCH RMS / MATCH PEAK) works out a gain per active source so
their loudness lines up, then writes it into the Gain field. One shot,
undoable, not a running processor. Works in 2-way and 4-way.

**Analyze** listens to the pair and suggests FFT, overlap and an engine, plus a
loudness warning. Has its own undo.

**Conform** (labelled *Freq Follow*, 2-way only) reshapes one source's pitch
contour or tonal balance toward the other's — anything from a gentle EQ tilt to
full F0-tracked pitch centring.

**AGC** (2-way only) balances loudness *during* the render — OFF / ±3 dB /
±6 dB with its own attack and release. Different from Level Match, which writes
a static number and stops.

## 4. The eight engines

One engine at a time. The old multi-slot blend is gone: averaging independent
renders of the same pair pulls everything back toward a shared
magnitude-crossfade baseline, which cancelled out whatever made each engine
worth having.

Five of the eight support true 4-way — one pass computing all four corners at
once. The other three (NMF, Granular, Partial) build their own internal
representation rather than sharing an FFT grid, so they run the older cascade
instead: morph A·B and C·D, then morph the results. That works, but it applies
the engine's character twice and the answer depends on how you paired them.

### STFT — phase vocoder

*Chip: STFT · key `stft` · STFT-domain · true 4-way*

The default engine.

A phase vocoder with instantaneous-frequency tracking. Rather than
interpolating raw phase between two sources — which wrecks coherence between
dissimilar material — it tracks each bin's rate of phase change and
accumulates forward. The magnitude blend is weighted by magnitude itself
rather than a flat alpha, which avoids the burble you get from treating loud
and quiet bins identically. Near a transient in the dominant source, phase
snaps to that source for a frame to keep attacks sharp.

| Param | Range | Default | Effect |
|---|---|---|---|
| POWER | 1.0–6.0 | 1.0 | Spectral contrast on the magnitude blend. 1.0 neutral, 2.0 emphasises peaks, 4.0+ goes glassy. (The old Sinusoidal engine turned out to be exactly this, so it lives here now.) |

**Good for:** most things. Start here.

### SMS — sinusoids plus residual

*Chip: SMS · key `sms` · STFT-domain · true 4-way*

Splits each source into a sinusoidal layer (the top spectral peaks, tracked as
partials) and a residual (noise floor, breath, texture). The sinusoids don't
crossfade in place — each of A's peaks migrates toward its nearest match in B,
so partials glide in frequency instead of one fading out while another fades
in underneath. The residuals are carried onto a shared distribution so the two
noise floors fuse rather than both surviving audibly in the middle.

| Param | Range | Default | Effect |
|---|---|---|---|
| PEAKS | 16–1024 | 256 | Peaks tracked as partials per frame; the rest falls to the residual. Below ~64 you start losing harmonics. |
| RESIDUAL WARP | 0.0–1.0 | 1.0 | 1.0 fuses both residuals. 0.0 is a plain crossfade, where both noise floors can survive as an audible dyad at the midpoint. |

**Good for:** pitched-to-pitched morphs where you want partials to glide.
Vowels, instruments.

### Formant (FMT) — LPC cross-synthesis

*Chip: FMT · key `formant` · STFT-domain · true 4-way*

Linear Predictive Coding splits each frame into an excitation (fine, buzzy
detail) and a spectral envelope (the resonant shape — vocal tract, instrument
body). The morph blends envelopes with envelopes and excitations with
excitations, then remultiplies. Real cross-synthesis, not a bin-by-bin fade. A
gain cap tames the peaks that appear where two sets of resonances happen to
line up.

| Param | Range | Default | Effect |
|---|---|---|---|
| ORDER | 4–128 | 40 | LPC order, roughly 1 + 2×(formant count). 40 covers 20+ formants. Below ~16 loses the higher ones; above ~60 it starts modelling noise as though it were formant structure. |

**Good for:** voice to voice, brass to strings — anywhere the perceived
identity should carry across while the detail changes.

### Transport (TRN) — optimal transport

*Chip: TRN · key `transport` · STFT-domain · true 4-way*

Builds each source's cumulative spectral-energy distribution and finds, for
every bin, its equal-quantile counterpart in the other — then carries both onto
a shared intermediate grid. Energy from A travels to where the matching energy
sits in B, rather than both fading in place. Closer to how a pitch slide
sounds than a crossfade is. The 4-way case is a true Wasserstein barycentre;
that one has a closed form.

| Param | Range | Default | Effect |
|---|---|---|---|
| WARP | 0.0–1.0 | 0.5 | Transport strength. 0 is a plain crossfade, 1 a full frequency-axis morph. |
| DOMAIN | Energy / Magnitude | Energy | Energy is a power-conserving splat — spectral energy is neither created nor destroyed as it stretches. Magnitude is the older density warp: a different character, not a worse one. |

**Good for:** slides, glissandi, anything that should read as motion rather
than dissolve. Happy at lower overlap settings.

### NMF — non-negative matrix factorization

*Chip: NMF · key `nmf` · own representation · cascade only*

Factorises each magnitude spectrogram into a small set of spectral atoms
(timbre) and an activation matrix (when each fires — rhythm). The morph
interpolates the two independently, so you can put A's rhythm in B's timbre,
or the reverse, or anywhere between. Falls back to STFT if scikit-learn is
missing or the factorization fails.

| Param | Range | Default | Effect |
|---|---|---|---|
| RANK | 2–128 | 16 | Atoms per source. Lower is blunter and cheaper. |
| TIMBRE | FOLLOW / 0–1 | FOLLOW | Crossfade weight for the atoms. FOLLOW tracks the morph position; a fixed value decouples timbre from the curve. |
| RHYTHM | FOLLOW / 0–1 | FOLLOW | Same for activations, independent of TIMBRE. Set TIMBRE=1, RHYTHM=0 for "B's timbre on A's rhythm". |
| PAIRING | Legacy / Spectral / Spectral+Rhythm | Legacy | How A's atoms are matched to B's — energy rank order, or by similarity. |
| MAX ITER | 200–5000 | 500 | Factorization passes. |
| TOL | 1e-3…1e-6 | 1e-4 | Convergence tightness. |

NMF caps its internal analysis FFT at 8192 and uses a fixed internal hop, so
the global OVERLAP does nothing to it. The badge shows this.

**Good for:** trading rhythm and timbre between sources. Drum machine into pad.

### Granular (GRN) — corpus-based grains

*Chip: GRN · key `granular` · own representation · cascade only*

Slices B into grains and builds a feature corpus (loudness, centroid,
bandwidth, flatness, timbre shape). For each output slot it finds the
best-matching B grain for what A is doing at that moment and reassembles — a
mosaic that follows A's shape using B's material. The morph position blends
between matching by similarity and playing grains in their original order.

| Param | Range | Default | Effect |
|---|---|---|---|
| SIZE | 5–500 ms | 40 ms | Grain length. Below ~5 ms the matcher thrashes; above ~100 ms it stops sounding granular. |
| JITTER | 0.0–1.0 | 0.1 | Randomness in selection. 0 is deterministic best-match, 1 is uniform random from the candidates. |
| MATCH MODE | RMS / TONE / MFCC / HYBRID | RMS | Which features grains are matched on. |
| SEED | any integer | 42 | RNG seed. Lock it for repeatable renders. |

Measured bit-identical across the whole FFT and overlap range — its cost is
priced on a fixed internal grid instead.

**Good for:** textures. One pad rebuilt out of another's material, keeping the
first one's movement.

### ERB — psychoacoustic envelope transfer

*Chip: ERB · key `erb` · STFT-domain · true 4-way*

Projects each spectrum onto a triangular filterbank spaced by Equivalent
Rectangular Bandwidth — the ear's own critical-band spacing, broader and more
timbre-faithful than Mel. The smooth ERB envelope is recovered by a
regularized pseudo-inverse, the fine excitation is separated out, envelopes
morph in the log domain and excitations linearly, then the two are
remultiplied.

Keeping the excitation matters: an earlier envelope-only version buzzed
audibly even at 0% and 100% morph. This one measured a >100× reduction in that
artifact.

| Param | Range | Default | Effect |
|---|---|---|---|
| BANDS | 20–80 | 40 | Filterbank resolution. 20 is a broad shape, 80 is detailed. |
| REG | 0.00001–0.001 | 0.0001 | Regularization on the envelope inverse. Higher is smoother and more stable, less detailed. |

**Good for:** envelope-shape morphs where you want an even psychoacoustic
result rather than the FFT-bin-linear spacing Formant's LPC gives you.

### Partial (PAR) — partial tracking (experimental)

*Chip: PAR · key `partial` · own representation · cascade only*

Peak-picks partials frame by frame with sub-bin refinement, links them into
trajectories over time, matches A's to B's, and interpolates frequency
(geometrically) and amplitude (linearly) along each pair — resynthesized
through a phase-continuous oscillator bank rather than an FFT. Anything not
captured as a partial goes to a separate residual lane.

It's the most detailed engine and the slowest: about **12× STFT**, and roughly
double SMS, which is the next slowest. In absolute terms that's still a few
seconds — a 10 s morph took 4.5 s at default settings on the reference machine,
against 0.4 s for STFT. Marked experimental in the UI, and it means it.

| Param | Range | Default | Effect |
|---|---|---|---|
| ENVELOPE | off / blend / transport | transport | How the spectral envelope is imposed on both lanes. Transport relocates envelope mass rather than crossfading it. |
| ENVELOPE STRENGTH | 0.0–1.0 | 1.0 | Strength of that; 0 disables the stage. |
| TRAVEL | off / matched / matched+free | matched | Which partials may move: matched pairs only, those plus unmatched ones migrating along the residual map, or none. |
| RESIDUAL LANE | transport / crossfade / off | transport | How the noise bed behaves. |
| MAX PARTIALS | 8–128 | 64 | Ceiling on tracked partials. Higher models more as sinusoids and runs slower; lower pushes more into the residual. |

There are about twenty more internal parameters — matching thresholds,
polyphony limits, envelope band shaping — that aren't exposed in the UI yet.
They're reachable through preset JSON if you want them.

**Good for:** the most surgical partial-by-partial morph here, when the other
engines' coarser blending isn't precise enough and you can spare the time.

### What happened to the others

The old 11–14 engine roster was cut back:

- **Sinusoidal (SIN)** folded into STFT's POWER — it was the same crossfade
  with a power-law tilt, byte-identical at POWER=1.0.
- **Wavelet and Neural/PCA** deleted. Both measured indistinguishable from a
  plain time-domain fade at constant alpha, and no neural model ever shipped
  behind "Neural" in the first place.
- **CQT and HPSS** are unregistered — the source is kept but they're not
  reachable. Both were cut on cost and quality, not concept (CQT's Griffin-Lim
  resynthesis took ~230 s for a 6 s render). An honest rebuild of either is a
  possible future project.
- **Resonator (RES)** unregistered but kept. What's there today is closer to a
  fader toward B with a modal bank than a real two-source modal decomposition.
- **Vocoder (VOC)** unregistered but kept, and likely to come back after beta
  as an effect rather than an engine — its carrier/modulator relationship
  ignores the morph trajectory entirely, which makes it a better fit for the
  chain.

## 5. Modulation matrix

One matrix drives both the morph and the effects — there's no separate FX
modulation panel. Add a route, pick a source and a target, set a bipolar
amount (−1 to 1; negative inverts).

**Sources**

| Source | What it is |
|---|---|
| A / B / C / D | That source's amplitude envelope, measured on Stage-1 audio (post-gain, pre-pitch/reverse/ADSR). An attack/release follower normalized to [0, 1] per render. |
| SRC | The FX chain's own input envelope. Effects-scope routes only, independent of A–D. |
| LFO | A synthesized oscillator: wave (sine/triangle/saw/square/sample-and-hold), **rate in Hz**, phase offset, bipolar/unipolar. The panel shows a live ceiling — the modulation is sampled once per analysis frame (morph) or per 512-sample block (effects), and above that ceiling it aliases, so the render clamps and tells you. |
| ENV | A drawable ADSR independent of any source, in fractions of the render timeline, with tension on attack and release. |

**Morph targets**

| Target | Range | Scaling |
|---|---|---|
| morph_alpha / crossfade | 0–1 | linear |
| xy_x / xy_y | 0–1 | linear |
| amp_amount | 0–2 | linear |
| nmf_timbre_alpha / nmf_rhythm_alpha | 0–1 | linear (NMF only) |

**Effects targets**

| Target | Range | Scaling |
|---|---|---|
| filter_cutoff | 20–22050 Hz | octave — base × 2^(env·amount·4) |
| filter_adsr_amount | ±10000 Hz | linear |
| sat_drive / sat_mix | 0–1 | linear |
| comp_threshold | −60–0 dB | linear |
| comp_ratio | 1–20 | linear |
| reverb_mix | 0–1 | linear |
| delay_mix / delay_feedback / delay_tone | 0–1 / 0–0.95 / 0–1 | linear |
| delay_time_ms | 1–5000 | linear |
| sub_amount | 0–1 | linear |

Cutoff is the one target scaled by octaves rather than linearly, because
cutoff perception is logarithmic — the same Hz shift is enormous at 100 Hz and
inaudible at 8 kHz. A route at amount 0.5 with a full envelope multiplies the
base cutoff by 4× wherever that base sits.

## 6. Effects

Six types, each addable more than once, each bypassable, removable and
reorderable.

**Compressor** — feed-forward, soft knee, log-domain detector.

| Param | Range | Default |
|---|---|---|
| Threshold | −60–0 dB | −18 dB |
| Ratio | 1.0–20.0 | 4.0 |
| Knee | 0–24 dB | 6 dB |
| Attack | seconds | 0.010 |
| Release | seconds | 0.100 |
| Auto Gain | on/off | on |

The readout shows this compressor's own gain reduction (not the whole chain's),
how much of the time it's actually working, and its measured make-up gain.

**Filter** — Butterworth low/high/band-pass with an optional ADSR on cutoff.

| Param | Range | Default |
|---|---|---|
| Mode | LPF / HPF / BPF | LPF |
| Cutoff | 20–20000 Hz | 1000 Hz |
| Env Amt | ±10000 Hz | 0 Hz |
| Envelope | full ADSR sub-panel | off |

Two things worth knowing. **Q** is stored for preset compatibility but isn't
applied — this Butterworth has no resonance term, and the field is disabled
with a note saying so.

And **the slope isn't a setting** — it depends on whether the cutoff moves.
Static, the filter runs zero-phase (forward then backward): 24 dB/oct, −6 dB at
the corner, no phase shift, at the cost of slight pre-ringing before sharp
attacks. Give ENV AMT any non-zero value, or route the matrix to cutoff, and it
becomes a single forward pass: 12 dB/oct, −3 dB at the corner. That switch on
its own is 12.4 dB brighter at 2 kHz. So the tone opens up the moment the
cutoff starts moving, before anything has actually swept anywhere. Worth
knowing before you blame the envelope.

A moving cutoff processes in 128-sample sub-blocks with interpolation and
continuous filter state, so it doesn't click.

**Saturation** — three characters.

| Param | Range | Default |
|---|---|---|
| Mode | Tape / Tube / Clipper | Tape |
| Drive | 0–1 | 0.5 |
| Mix | 0–1 | 1.0 |

Tape is a symmetric tanh — warm, gentle. Tube is asymmetric, so it adds even
harmonics, and carries a 10 Hz DC blocker because that asymmetry otherwise
leaves a non-zero mean eating your headroom. Clipper has a smooth knee that
goes brick wall when pushed.

**Reverb** — Freeverb-style: parallel combs into series allpasses.

| Param | Range | Default |
|---|---|---|
| Room Size | 0–1 | 0.5 |
| Damping | 0–1 | 0.5 |
| Pre-delay | ms | 0 |
| Mix | 0–1 | 0.3 |

**Tape Delay** — a tape echo, not a clean digital one. The read head wanders,
the feedback path darkens each pass, and the loop soft-clips so runaway
feedback settles into self-oscillation rather than exploding.

| Param | Range | Default |
|---|---|---|
| Time | ms | 350 |
| Feedback | 0–0.95 | 0.40 |
| Wow/Flutter | 0–1 | 0.25 |
| Tone | 0–1 (1 bright) | 0.5 |
| Drive | 0–1 | 0.3 |
| Mix | 0–1 | 0.35 |

Modulating the time is varispeed on purpose: it moves the playback head
through the recorded buffer, so the repeats pitch-bend like real tape instead
of crossfading between two clean taps.

**Subharmonic** — fundamental reinforcement or an octave-below layer, on an
autocorrelation pitch tracker with confidence gating.

| Param | Range | Default |
|---|---|---|
| Mode | Reinforce / Synth / Both | Both |
| Amount | 0–1 | 0.5 |
| Tone | 0–1 | 0.3 |
| Mix | 0–1 | 1.0 |
| Attack | 1–200 ms | 20 ms |
| Release | 1–500 ms | 20 ms |

Reinforce is a tracking resonant band-pass on the existing fundamental; Synth
adds a phase-continuous oscillator an octave below; Both sums them.

## 7. Output

Rendering is still two actions — **RENDER STAGE 1** then **RENDER FX**. A
single unified render is built but not yet wired to the UI.

You can point Stage 2 at something other than the morph: the render-source
toggle feeds the chain from a raw source (A–D) or the previous render, which
is handy for auditioning an effect on dry material.

**Wet/dry** — once Stage 2 exists, the slider auditions any mix instantly in
the browser with no re-render, and only bakes in when you save. The Save button
tracks it (`⤓ WAV · 62% WET`) so you always know what you're about to get.

Output is 44.1 kHz 32-bit float WAV, stereo. The engine is mono internally and
the channels are duplicated — true stereo morphing is a future item. A soft
limiter leaves anything at or below 0.95 alone and only shapes peaks above it.
No hard clipping.

## 8. Presets

A preset (schema v2) captures FFT, overlap, length, channels, the active engine
and its parameters, the full parameter bank for all eight engines, the motion
state, both modulation stores, the effects chain, and every source's settings.
Filenames are kept as a hint; the audio never is.

Old presets migrate on load — a pre-schema file is treated as v0 and stamped
forward. A few retired fields (the old quality tier, the multi-slot membership
list) are ignored rather than raising an error. If an old file somehow carries
more than one engine at non-zero mix — you can't produce that from the current
UI, but a hand-edited file could — it collapses to a single engine.

## 9. Scripting and the HTTP API

TRANSMUTATION is Flask plus HTMX: nearly every control posts to an endpoint
that mutates a per-tab state dict and returns an HTML fragment. All of it is
scriptable.

**Pages**

| Method | Path | Returns |
|---|---|---|
| GET | `/` | The Studio |
| GET | `/effects` | FX page (also the no-JS fallback) |
| GET | `/wizard` | The wizard |

**Settings**

| Method | Path | Notes |
|---|---|---|
| POST | `/set/globals` | FFT, OVERLAP, LENGTH, CHANNELS |
| POST | `/set/preprocess` | Conform / AGC |
| POST | `/set/param` | Generic single-field setter |
| POST | `/set/engine` | Engine-panel batch update |
| POST | `/set/engine/mode` | Motion-engine mode |
| POST | `/set/theme` | Light/dark, persisted |

**Sources**

| Method | Path | Notes |
|---|---|---|
| POST | `/source/<id>` | Multipart upload, or `action=` one of conform_revert / pitch_up / pitch_down / reverse / trim_reset / toggle_enabled |
| POST | `/source/level_match` | Loudness match |
| POST | `/source/analyze`, `/analyze/apply`, `/analyze/undo` | Suggest and apply a starting point |

**Engine and modulation**

| Method | Path | Notes |
|---|---|---|
| POST | `/set/algorithm` | Pick the active engine |
| POST | `/modroute/add`, `/fx/modroute/add` | Add a route |
| POST | `/modroute/<i>/set`, `/fx/modroute/<i>/set` | Update route i |
| POST | `/modroute/<i>/delete`, `/fx/modroute/<i>/delete` | Remove route i |

**Effects**

| Method | Path | Notes |
|---|---|---|
| POST | `/fx/add/<effect_type>` | compressor, filter, saturation, reverb, tapedelay, subharmonic |
| POST | `/fx/<id>/reorder`, `/toggle`, `/remove`, `/params` | Manage a slot |
| POST | `/fx/source/set` | Choose the Stage-2 input |

**Rendering**

| Method | Path | Notes |
|---|---|---|
| POST | `/render/stage1` | The morph |
| POST | `/render/stage2` | The effects |
| GET | `/api/render/progress` | Poll |
| POST | `/render/abort` | Cancel |
| GET | `/render/stage1/save`, `/render/stage2/save` | Download the WAV |

**Presets**

| Method | Path | Notes |
|---|---|---|
| POST | `/preset/action` | `action=save\|load\|delete\|export\|import` |
| GET | `/preset/export` | Export everything |

Undo and redo are `POST /undo` and `POST /redo` — an eight-deep action stack,
separate from your browser's Ctrl/Cmd+Z.

### A worked example

```python
import requests, time
S = requests.Session()          # the cookie carries the tab id
BASE = "http://localhost:5001"   # the address the app prints at launch; 5001 unless that port was taken
S.get(f"{BASE}/")               # establish the tab

with open("kick.wav", "rb") as f:
    S.post(f"{BASE}/source/a", files={"file": f})
with open("pad.wav", "rb") as f:
    S.post(f"{BASE}/source/b", files={"file": f})

S.post(f"{BASE}/set/globals", data={
    "length": "4.0", "fft": "8192", "overlap": "4", "channels": "2",
})
S.post(f"{BASE}/set/algorithm", data={"algorithm": "transport"})

S.post(f"{BASE}/modroute/add")
S.post(f"{BASE}/modroute/0/set",
       data={"source": "a", "target": "filter_cutoff", "amount": "0.5"})

S.post(f"{BASE}/render/stage1")
while not S.get(f"{BASE}/api/render/progress").json().get("complete"):
    time.sleep(0.2)
S.post(f"{BASE}/render/stage2")
while not S.get(f"{BASE}/api/render/progress").json().get("complete"):
    time.sleep(0.2)

open("morph_out.wav", "wb").write(S.get(f"{BASE}/render/stage2/save").content)
```

### Skipping the web layer

`engine/morph.py::SpectralMorpher` is a plain Python class, if you'd rather not
go through HTTP:

```python
from engine.morph import SpectralMorpher

params = {"mode": "stft", "fft_size": 8192, "overlap": 4,
          "length": 4.0, "alg_params": {}}
morpher = SpectralMorpher(params)
audio_out, sr = morpher.process(
    sources={"a": (audio_a_f64, 44100), "b": (audio_b_f64, 44100)},
    source_params={"a": {"gain_db": 0.0}, "b": {"gain_db": 0.0}},
    mod_routes=[],
)
```

`sources` maps a/b/c/d to (float64 array, sample rate). `source_params` carries
trim, reverse, pitch_cents, adsr and gain_db per source. `mode` is any of the
eight engine keys: `stft`, `sms`, `formant`, `transport`, `nmf`, `granular`,
`erb`, `partial`.

Note the key names — `mode` and `fft_size`, not `algorithm` and `fft`. Wrong
keys are ignored silently, and you get an STFT render at defaults while
wondering why nothing changed.

## 10. Glossary

| Term | Meaning |
|---|---|
| Alpha | The morph position, [0, 1]. 0 is pure A, 1 is pure B. It is each engine's mixture coordinate, not a perceptual distance: 0.5 is not guaranteed to sound halfway between the sources, and where it lands differs per engine and per pair. The motion canvas drives it over time. |
| Cascade | The 4-way fallback for engines without a true pass: morph A·B and C·D, then morph the results. |
| Conform | Pre-morph matching — reshapes one source's loudness, tone or pitch toward the other's. |
| LPC | Linear Predictive Coding, behind the Formant engine's envelope/excitation split. |
| Mod matrix | The routing table from sources (envelopes, LFO, ENV) to morph or effects parameters. |
| NMF | Non-negative matrix factorization — spectrogram into atoms and activations. |
| Octave scaling | Multiplicative modulation scaling, base × 2^(env·amount·4), used for cutoff. |
| Stage 1 / Stage 2 | Stage 1 is source prep plus the morph. Stage 2 is pitch/reverse/ADSR plus effects. |
| STFT-domain | An engine composing on a shared FFT grid (STFT, SMS, Formant, Transport, ERB) rather than building its own representation (NMF, Granular, Partial). |
| True 4-way | One simultaneous render of all four corners. STFT, SMS, Formant, Transport, ERB. |
| Wet/dry | The Stage-2 slider that auditions any mix live and bakes only on save. |

---

## Known gaps

Still missing:

- Rendering is two actions. A single render route exists in the codebase but
  isn't wired to the UI yet.
- A few parameters (Transport's DOMAIN, several Partial internals) are stored
  and survive a preset round-trip but aren't modulation targets.
- Output is mono internally, duplicated to stereo.
- The USER preset library ships empty. A factory bank of 16 starters ships
  in `presets/factory/`; your own saves go to `presets/` and shadow a factory
  file of the same name.

Measured numbers came off the reference machine. Yours will differ.
