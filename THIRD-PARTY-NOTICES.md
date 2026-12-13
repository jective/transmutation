# Third-party notices — TRANSMUTATION

TRANSMUTATION itself is GPL-3.0-or-later, Copyright (C) 2026
Aidan McDonald. Full text in `LICENSE`, which the build copies into the
installed folder.

On Mac, open Transmutation.app's package contents. The notices and licence
files are in `Contents/Resources`, and the Python libraries are in
`Contents/Frameworks`. On Windows, paths below are relative to the installation
directory. For the fonts and htmx on Mac, replace `_internal\` with
`Contents/Resources/` and use forward slashes.

## Mac audio components · 0.95.1-beta · 13 December 2026

The pitch tool and its nine libraries are in `vendor/rubberband/mac/`.
The Intel files came from the local /usr/local Homebrew installation and
the Apple silicon files from /opt/homebrew. Their library paths were made
relative on 13 December 2026 and the two architectures combined. The
application itself runs on Apple silicon only.

| File | Upstream version (arm64 / x86_64 when different) | Licence | Licence file |
|---|---|---|---|
| `rubberband` | Rubber Band 4.0.0 | GPL-2.0-or-later | `../COPYING.txt` |
| `libsamplerate.0.dylib` | 0.2.2 | BSD-2-Clause | `libsamplerate-LICENSE.txt` |
| `libsndfile.1.dylib` | 1.2.2 (Homebrew revision 1) | LGPL-2.1-or-later | `libsndfile-LICENSE.txt` |
| `libogg.0.dylib` | 1.3.6 | BSD-3-Clause | `libogg-LICENSE.txt` |
| `libvorbis.0.dylib`, `libvorbisenc.2.dylib` | 1.3.7 | BSD-3-Clause | `libvorbis-LICENSE.txt` |
| `libFLAC.14.dylib` | 1.5.0 | BSD-3-Clause | `flac-LICENSE.txt` |
| `libopus.0.dylib` | 1.6.1 | BSD-3-Clause | `opus-LICENSE.txt` |
| `libmpg123.0.dylib` | 1.33.5 / 1.33.7 | LGPL-2.1-only | `mpg123-LICENSE.txt` |
| `libmp3lame.0.dylib` | [LAME](https://lame.sourceforge.io/) 3.100 / 4.0 | LGPL-2.0-or-later | `lame-LICENSE.txt` |

Rubber Band © 2007–2024 Particular Programs Ltd. mpg123 © 1995–2020
Michael Hipp and others. See the licence files for full credits and terms.

Python loads separate audio libraries from its wheels.

| File | Version | Licence | Licence file |
|---|---|---|---|
| `_soundfile_data/libsndfile_arm64.dylib` | libsndfile 1.2.2 via soundfile 0.13.1 | LGPL-2.1-or-later | `_soundfile_data/COPYING` |
| `_sounddevice_data/portaudio-binaries/libportaudio.dylib` | PortAudio V19.7.0-devel via sounddevice 0.5.5 | MIT | `vendor/rubberband/mac/portaudio-LICENSE.txt` |

## Fonts — licence text ships beside the font files

The SIL Open Font License requires its text to accompany the fonts whenever
they are redistributed. Both files sit in the same directory as the `.woff2`
they cover, so the two cannot be separated by a partial copy.

| Component | Licence | Text at |
|---|---|---|
| Inter | SIL OFL 1.1 — Copyright (c) 2016 The Inter Project Authors | `_internal\static\vendor\fonts\OFL-Inter.txt` |
| JetBrains Mono | SIL OFL 1.1 — Copyright 2020 The JetBrains Mono Project Authors | `_internal\static\vendor\fonts\OFL-JetBrainsMono.txt` |

## Rubber Band Library — GPL, and it carries a source obligation

On Windows, `rubberband.exe` 4.0.0 and its `sndfile.dll` are bundled at
`_internal\vendor\rubberband\`, with the upstream `COPYING.txt` and
`README.txt` in the same directory.

Rubber Band Library is **GPL-2.0-or-later** (dual-licensed commercially for
proprietary use, which does not apply here). This project is
GPL-3.0-or-later, so combining is permitted.

The corresponding Rubber Band 4.0.0 source must be available with the
distribution. Upstream publishes [the 4.0.0 archive](https://breakfastquay.com/files/releases/rubberband-4.0.0.tar.bz2).
For modified binaries, include the applicable changes and build instructions.

## Python runtime and libraries

Flask, numpy, scipy, librosa, numba, scikit-learn, PyWavelets, soundfile,
sounddevice, pyloudnorm, pyrubberband and their transitive dependencies are
included. On Windows, package licence texts are under `_internal\<package>-<version>.dist-info\`
(e.g. `numpy-1.26.4.dist-info\LICENSE.txt`,
`librosa-0.10.2.post1.dist-info\LICENSE.md`). These are predominantly
BSD/MIT-family permissive licences; read the per-package file for the
authoritative terms rather than relying on that summary.

On Windows, `libsndfile` (LGPL) ships twice and independently: once via the `soundfile`
wheel at `_internal\_soundfile_data\` (with its `COPYING`), and once as the
`sndfile.dll` that `rubberband.exe` loads from its own directory. PortAudio
ships via the `sounddevice` wheel at `_internal\_sounddevice_data\`.

## htmx

| Component | Licence | Text at |
|---|---|---|
| htmx 1.9.12 | Zero-Clause BSD (0BSD) | `_internal\static\vendor\htmx-LICENSE.txt` |

The version is the string read out of `htmx.min.js` itself, not a guess, and
the licence text is the verbatim upstream `LICENSE`.

## Other Mac native files

The main executable `MacOS/transmutation` contains Transmutation 0.95.1-beta
(GPL-3.0-or-later) and the PyInstaller 6.2.0 bootloader (GPL-2.0-or-later
with the PyInstaller bootloader exception). The Python licence is in
`python-license/LICENSE.txt`. See each distribution's `.dist-info` directory
for the accompanying notices. For the SciPy support libraries, the versions
below are the Mach-O current versions in the 1.17.1 wheel.

| File | Component and version | Licence |
|---|---|---|
| `Python.framework/Versions/3.11/Python` | CPython 3.11.9 | PSF-2.0 |
| `libcrypto.3.dylib`, `libssl.3.dylib` | OpenSSL 3.0.13 | Apache-2.0 |
| `libncursesw.5.dylib` | ncurses 5.7 (20081102) | MIT-style ncurses licence |
| `libgcc_s.1.1.dylib` | GCC runtime 1.1.0 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| `libgfortran.5.dylib` | GNU Fortran runtime 6.0.0 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| `libquadmath.0.dylib` | GNU quadmath 1.0.0 | LGPL-2.1-or-later |
| `libomp.dylib` | LLVM OpenMP 5.0.20140926 (scikit-learn 1.8.0) | Apache-2.0 WITH LLVM-exception |
| `libllvmlite.dylib` | llvmlite 0.47.0, LLVM 20.1.8 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |

### Python extension modules

Each entry names the providing package, its version and the licence for
the listed files. Paths are relative to `Contents/Frameworks`.

#### Brotli 1.2.0 · MIT

- `_brotli.cpython-311-darwin.so`

#### CFFI 2.0.0 · MIT

- `_cffi_backend.cpython-311-darwin.so`

#### CPython 3.11.9 · PSF-2.0

- `lib-dynload/_asyncio.cpython-311-darwin.so`
- `lib-dynload/_bisect.cpython-311-darwin.so`
- `lib-dynload/_blake2.cpython-311-darwin.so`
- `lib-dynload/_bz2.cpython-311-darwin.so`
- `lib-dynload/_codecs_cn.cpython-311-darwin.so`
- `lib-dynload/_codecs_hk.cpython-311-darwin.so`
- `lib-dynload/_codecs_iso2022.cpython-311-darwin.so`
- `lib-dynload/_codecs_jp.cpython-311-darwin.so`
- `lib-dynload/_codecs_kr.cpython-311-darwin.so`
- `lib-dynload/_codecs_tw.cpython-311-darwin.so`
- `lib-dynload/_contextvars.cpython-311-darwin.so`
- `lib-dynload/_csv.cpython-311-darwin.so`
- `lib-dynload/_ctypes.cpython-311-darwin.so`
- `lib-dynload/_curses.cpython-311-darwin.so`
- `lib-dynload/_datetime.cpython-311-darwin.so`
- `lib-dynload/_decimal.cpython-311-darwin.so`
- `lib-dynload/_elementtree.cpython-311-darwin.so`
- `lib-dynload/_hashlib.cpython-311-darwin.so`
- `lib-dynload/_heapq.cpython-311-darwin.so`
- `lib-dynload/_json.cpython-311-darwin.so`
- `lib-dynload/_lsprof.cpython-311-darwin.so`
- `lib-dynload/_lzma.cpython-311-darwin.so`
- `lib-dynload/_md5.cpython-311-darwin.so`
- `lib-dynload/_multibytecodec.cpython-311-darwin.so`
- `lib-dynload/_multiprocessing.cpython-311-darwin.so`
- `lib-dynload/_opcode.cpython-311-darwin.so`
- `lib-dynload/_pickle.cpython-311-darwin.so`
- `lib-dynload/_posixshmem.cpython-311-darwin.so`
- `lib-dynload/_posixsubprocess.cpython-311-darwin.so`
- `lib-dynload/_queue.cpython-311-darwin.so`
- `lib-dynload/_random.cpython-311-darwin.so`
- `lib-dynload/_scproxy.cpython-311-darwin.so`
- `lib-dynload/_sha1.cpython-311-darwin.so`
- `lib-dynload/_sha256.cpython-311-darwin.so`
- `lib-dynload/_sha3.cpython-311-darwin.so`
- `lib-dynload/_sha512.cpython-311-darwin.so`
- `lib-dynload/_socket.cpython-311-darwin.so`
- `lib-dynload/_ssl.cpython-311-darwin.so`
- `lib-dynload/_statistics.cpython-311-darwin.so`
- `lib-dynload/_struct.cpython-311-darwin.so`
- `lib-dynload/_typing.cpython-311-darwin.so`
- `lib-dynload/_uuid.cpython-311-darwin.so`
- `lib-dynload/array.cpython-311-darwin.so`
- `lib-dynload/audioop.cpython-311-darwin.so`
- `lib-dynload/binascii.cpython-311-darwin.so`
- `lib-dynload/cmath.cpython-311-darwin.so`
- `lib-dynload/fcntl.cpython-311-darwin.so`
- `lib-dynload/grp.cpython-311-darwin.so`
- `lib-dynload/math.cpython-311-darwin.so`
- `lib-dynload/mmap.cpython-311-darwin.so`
- `lib-dynload/pyexpat.cpython-311-darwin.so`
- `lib-dynload/readline.cpython-311-darwin.so`
- `lib-dynload/resource.cpython-311-darwin.so`
- `lib-dynload/select.cpython-311-darwin.so`
- `lib-dynload/syslog.cpython-311-darwin.so`
- `lib-dynload/termios.cpython-311-darwin.so`
- `lib-dynload/unicodedata.cpython-311-darwin.so`
- `lib-dynload/zlib.cpython-311-darwin.so`

#### MarkupSafe 3.0.3 · BSD-3-Clause

- `markupsafe/_speedups.cpython-311-darwin.so`

#### NumPy 2.4.4 · BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0

- `numpy/_core/_multiarray_tests.cpython-311-darwin.so`
- `numpy/_core/_multiarray_umath.cpython-311-darwin.so`
- `numpy/_core/_operand_flag_tests.cpython-311-darwin.so`
- `numpy/_core/_rational_tests.cpython-311-darwin.so`
- `numpy/_core/_simd.cpython-311-darwin.so`
- `numpy/_core/_struct_ufunc_tests.cpython-311-darwin.so`
- `numpy/_core/_umath_tests.cpython-311-darwin.so`
- `numpy/fft/_pocketfft_umath.cpython-311-darwin.so`
- `numpy/linalg/_umath_linalg.cpython-311-darwin.so`
- `numpy/linalg/lapack_lite.cpython-311-darwin.so`
- `numpy/random/_bounded_integers.cpython-311-darwin.so`
- `numpy/random/_common.cpython-311-darwin.so`
- `numpy/random/_generator.cpython-311-darwin.so`
- `numpy/random/_mt19937.cpython-311-darwin.so`
- `numpy/random/_pcg64.cpython-311-darwin.so`
- `numpy/random/_philox.cpython-311-darwin.so`
- `numpy/random/_sfc64.cpython-311-darwin.so`
- `numpy/random/bit_generator.cpython-311-darwin.so`
- `numpy/random/mtrand.cpython-311-darwin.so`

#### Numba 0.65.1 · BSD-2-Clause

- `numba/_devicearray.cpython-311-darwin.so`
- `numba/_dispatcher.cpython-311-darwin.so`
- `numba/_dynfunc.cpython-311-darwin.so`
- `numba/_helperlib.cpython-311-darwin.so`
- `numba/core/runtime/_nrt_python.cpython-311-darwin.so`
- `numba/core/typeconv/_typeconv.cpython-311-darwin.so`
- `numba/cuda/cudadrv/_extras.cpython-311-darwin.so`
- `numba/experimental/jitclass/_box.cpython-311-darwin.so`
- `numba/mviewbuf.cpython-311-darwin.so`
- `numba/np/ufunc/_internal.cpython-311-darwin.so`
- `numba/np/ufunc/_num_threads.cpython-311-darwin.so`
- `numba/np/ufunc/omppool.cpython-311-darwin.so`
- `numba/np/ufunc/workqueue.cpython-311-darwin.so`

#### PyObjC Cocoa 13.1 · MIT

- `AppKit/_AppKit.cpython-311-darwin.so`
- `AppKit/_inlines.cpython-311-darwin.so`
- `CoreFoundation/_CoreFoundation.cpython-311-darwin.so`
- `CoreFoundation/_inlines.cpython-311-darwin.so`
- `Foundation/_Foundation.cpython-311-darwin.so`
- `Foundation/_inlines.cpython-311-darwin.so`

#### PyObjC Core 13.1 · MIT

- `objc/_machsignals.cpython-311-darwin.so`
- `objc/_objc.cpython-311-darwin.so`

#### PyObjC WebKit 13.1 · MIT

- `WebKit/_WebKit.cpython-311-darwin.so`

#### PyWavelets 1.9.0 · MIT AND BSD-3-Clause

- `pywt/_extensions/_cwt.cpython-311-darwin.so`
- `pywt/_extensions/_dwt.cpython-311-darwin.so`
- `pywt/_extensions/_pywt.cpython-311-darwin.so`
- `pywt/_extensions/_swt.cpython-311-darwin.so`

#### PyYAML 6.0.3 · MIT

- `yaml/_yaml.cpython-311-darwin.so`

#### SciPy 1.17.1 · BSD-3-Clause

- `scipy/_cyutility.cpython-311-darwin.so`
- `scipy/_lib/_ccallback_c.cpython-311-darwin.so`
- `scipy/_lib/_fpumode.cpython-311-darwin.so`
- `scipy/_lib/_test_ccallback.cpython-311-darwin.so`
- `scipy/_lib/_test_deprecation_call.cpython-311-darwin.so`
- `scipy/_lib/_test_deprecation_def.cpython-311-darwin.so`
- `scipy/_lib/_uarray/_uarray.cpython-311-darwin.so`
- `scipy/_lib/messagestream.cpython-311-darwin.so`
- `scipy/cluster/_hierarchy.cpython-311-darwin.so`
- `scipy/cluster/_optimal_leaf_ordering.cpython-311-darwin.so`
- `scipy/cluster/_vq.cpython-311-darwin.so`
- `scipy/fft/_pocketfft/pypocketfft.cpython-311-darwin.so`
- `scipy/fftpack/convolve.cpython-311-darwin.so`
- `scipy/integrate/_dop.cpython-311-darwin.so`
- `scipy/integrate/_odepack.cpython-311-darwin.so`
- `scipy/integrate/_quadpack.cpython-311-darwin.so`
- `scipy/integrate/_test_multivariate.cpython-311-darwin.so`
- `scipy/integrate/_vode.cpython-311-darwin.so`
- `scipy/interpolate/_dfitpack.cpython-311-darwin.so`
- `scipy/interpolate/_dierckx.cpython-311-darwin.so`
- `scipy/interpolate/_fitpack.cpython-311-darwin.so`
- `scipy/interpolate/_interpnd.cpython-311-darwin.so`
- `scipy/interpolate/_ppoly.cpython-311-darwin.so`
- `scipy/interpolate/_rbfinterp_pythran.cpython-311-darwin.so`
- `scipy/interpolate/_rgi_cython.cpython-311-darwin.so`
- `scipy/io/_fast_matrix_market/_fmm_core.cpython-311-darwin.so`
- `scipy/io/matlab/_mio5_utils.cpython-311-darwin.so`
- `scipy/io/matlab/_mio_utils.cpython-311-darwin.so`
- `scipy/io/matlab/_streams.cpython-311-darwin.so`
- `scipy/linalg/_batched_linalg.cpython-311-darwin.so`
- `scipy/linalg/_cythonized_array_utils.cpython-311-darwin.so`
- `scipy/linalg/_decomp_interpolative.cpython-311-darwin.so`
- `scipy/linalg/_decomp_lu_cython.cpython-311-darwin.so`
- `scipy/linalg/_decomp_update.cpython-311-darwin.so`
- `scipy/linalg/_fblas.cpython-311-darwin.so`
- `scipy/linalg/_flapack.cpython-311-darwin.so`
- `scipy/linalg/_linalg_pythran.cpython-311-darwin.so`
- `scipy/linalg/_matfuncs_expm.cpython-311-darwin.so`
- `scipy/linalg/_matfuncs_schur_sqrtm.cpython-311-darwin.so`
- `scipy/linalg/_matfuncs_sqrtm_triu.cpython-311-darwin.so`
- `scipy/linalg/_solve_toeplitz.cpython-311-darwin.so`
- `scipy/linalg/cython_blas.cpython-311-darwin.so`
- `scipy/linalg/cython_lapack.cpython-311-darwin.so`
- `scipy/ndimage/_ctest.cpython-311-darwin.so`
- `scipy/ndimage/_cytest.cpython-311-darwin.so`
- `scipy/ndimage/_nd_image.cpython-311-darwin.so`
- `scipy/ndimage/_ni_label.cpython-311-darwin.so`
- `scipy/ndimage/_rank_filter_1d.cpython-311-darwin.so`
- `scipy/odr/__odrpack.cpython-311-darwin.so`
- `scipy/optimize/_bglu_dense.cpython-311-darwin.so`
- `scipy/optimize/_direct.cpython-311-darwin.so`
- `scipy/optimize/_group_columns.cpython-311-darwin.so`
- `scipy/optimize/_highspy/_core.cpython-311-darwin.so`
- `scipy/optimize/_highspy/_highs_options.cpython-311-darwin.so`
- `scipy/optimize/_lbfgsb.cpython-311-darwin.so`
- `scipy/optimize/_lsap.cpython-311-darwin.so`
- `scipy/optimize/_lsq/givens_elimination.cpython-311-darwin.so`
- `scipy/optimize/_minpack.cpython-311-darwin.so`
- `scipy/optimize/_moduleTNC.cpython-311-darwin.so`
- `scipy/optimize/_pava_pybind.cpython-311-darwin.so`
- `scipy/optimize/_slsqplib.cpython-311-darwin.so`
- `scipy/optimize/_trlib/_trlib.cpython-311-darwin.so`
- `scipy/optimize/_zeros.cpython-311-darwin.so`
- `scipy/optimize/cython_optimize/_zeros.cpython-311-darwin.so`
- `scipy/signal/_max_len_seq_inner.cpython-311-darwin.so`
- `scipy/signal/_peak_finding_utils.cpython-311-darwin.so`
- `scipy/signal/_sigtools.cpython-311-darwin.so`
- `scipy/signal/_sosfilt.cpython-311-darwin.so`
- `scipy/signal/_spline.cpython-311-darwin.so`
- `scipy/signal/_upfirdn_apply.cpython-311-darwin.so`
- `scipy/sparse/_csparsetools.cpython-311-darwin.so`
- `scipy/sparse/_sparsetools.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_flow.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_matching.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_min_spanning_tree.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_reordering.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_shortest_path.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_tools.cpython-311-darwin.so`
- `scipy/sparse/csgraph/_traversal.cpython-311-darwin.so`
- `scipy/sparse/linalg/_dsolve/_superlu.cpython-311-darwin.so`
- `scipy/sparse/linalg/_eigen/arpack/_arpacklib.cpython-311-darwin.so`
- `scipy/sparse/linalg/_propack.cpython-311-darwin.so`
- `scipy/spatial/_ckdtree.cpython-311-darwin.so`
- `scipy/spatial/_distance_pybind.cpython-311-darwin.so`
- `scipy/spatial/_distance_wrap.cpython-311-darwin.so`
- `scipy/spatial/_hausdorff.cpython-311-darwin.so`
- `scipy/spatial/_qhull.cpython-311-darwin.so`
- `scipy/spatial/_voronoi.cpython-311-darwin.so`
- `scipy/spatial/transform/_rigid_transform_cy.cpython-311-darwin.so`
- `scipy/spatial/transform/_rotation_cy.cpython-311-darwin.so`
- `scipy/special/_comb.cpython-311-darwin.so`
- `scipy/special/_ellip_harm_2.cpython-311-darwin.so`
- `scipy/special/_gufuncs.cpython-311-darwin.so`
- `scipy/special/_specfun.cpython-311-darwin.so`
- `scipy/special/_special_ufuncs.cpython-311-darwin.so`
- `scipy/special/_test_internal.cpython-311-darwin.so`
- `scipy/special/_ufuncs.cpython-311-darwin.so`
- `scipy/special/_ufuncs_cxx.cpython-311-darwin.so`
- `scipy/special/cython_special.cpython-311-darwin.so`
- `scipy/stats/_ansari_swilk_statistics.cpython-311-darwin.so`
- `scipy/stats/_biasedurn.cpython-311-darwin.so`
- `scipy/stats/_levy_stable/levyst.cpython-311-darwin.so`
- `scipy/stats/_qmc_cy.cpython-311-darwin.so`
- `scipy/stats/_qmvnt_cy.cpython-311-darwin.so`
- `scipy/stats/_rcont/rcont.cpython-311-darwin.so`
- `scipy/stats/_sobol.cpython-311-darwin.so`
- `scipy/stats/_stats.cpython-311-darwin.so`
- `scipy/stats/_stats_pythran.cpython-311-darwin.so`
- `scipy/stats/_unuran/unuran_wrapper.cpython-311-darwin.so`

#### charset-normalizer 3.4.7 · MIT

- `charset_normalizer/cd.cpython-311-darwin.so`
- `charset_normalizer/md.cpython-311-darwin.so`

#### cryptography 46.0.3 · Apache-2.0 OR BSD-3-Clause

- `cryptography/hazmat/bindings/_rust.abi3.so`

#### msgpack 1.1.2 · Apache-2.0

- `msgpack/_cmsgpack.cpython-311-darwin.so`

#### scikit-learn 1.8.0 · BSD-3-Clause

- `sklearn/__check_build/_check_build.cpython-311-darwin.so`
- `sklearn/_cyutility.cpython-311-darwin.so`
- `sklearn/_isotonic.cpython-311-darwin.so`
- `sklearn/_loss/_loss.cpython-311-darwin.so`
- `sklearn/cluster/_dbscan_inner.cpython-311-darwin.so`
- `sklearn/cluster/_hdbscan/_linkage.cpython-311-darwin.so`
- `sklearn/cluster/_hdbscan/_reachability.cpython-311-darwin.so`
- `sklearn/cluster/_hdbscan/_tree.cpython-311-darwin.so`
- `sklearn/cluster/_hierarchical_fast.cpython-311-darwin.so`
- `sklearn/cluster/_k_means_common.cpython-311-darwin.so`
- `sklearn/cluster/_k_means_elkan.cpython-311-darwin.so`
- `sklearn/cluster/_k_means_lloyd.cpython-311-darwin.so`
- `sklearn/cluster/_k_means_minibatch.cpython-311-darwin.so`
- `sklearn/datasets/_svmlight_format_fast.cpython-311-darwin.so`
- `sklearn/decomposition/_cdnmf_fast.cpython-311-darwin.so`
- `sklearn/decomposition/_online_lda_fast.cpython-311-darwin.so`
- `sklearn/ensemble/_gradient_boosting.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/_binning.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/_bitset.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/_gradient_boosting.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/_predictor.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/common.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/histogram.cpython-311-darwin.so`
- `sklearn/ensemble/_hist_gradient_boosting/splitting.cpython-311-darwin.so`
- `sklearn/feature_extraction/_hashing_fast.cpython-311-darwin.so`
- `sklearn/linear_model/_cd_fast.cpython-311-darwin.so`
- `sklearn/linear_model/_sag_fast.cpython-311-darwin.so`
- `sklearn/linear_model/_sgd_fast.cpython-311-darwin.so`
- `sklearn/manifold/_barnes_hut_tsne.cpython-311-darwin.so`
- `sklearn/manifold/_utils.cpython-311-darwin.so`
- `sklearn/metrics/_dist_metrics.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_argkmin.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_argkmin_classmode.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_base.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_datasets_pair.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_middle_term_computer.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_radius_neighbors.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_distances_reduction/_radius_neighbors_classmode.cpython-311-darwin.so`
- `sklearn/metrics/_pairwise_fast.cpython-311-darwin.so`
- `sklearn/metrics/cluster/_expected_mutual_info_fast.cpython-311-darwin.so`
- `sklearn/neighbors/_ball_tree.cpython-311-darwin.so`
- `sklearn/neighbors/_kd_tree.cpython-311-darwin.so`
- `sklearn/neighbors/_partition_nodes.cpython-311-darwin.so`
- `sklearn/neighbors/_quad_tree.cpython-311-darwin.so`
- `sklearn/preprocessing/_csr_polynomial_expansion.cpython-311-darwin.so`
- `sklearn/preprocessing/_target_encoder_fast.cpython-311-darwin.so`
- `sklearn/svm/_liblinear.cpython-311-darwin.so`
- `sklearn/svm/_libsvm.cpython-311-darwin.so`
- `sklearn/svm/_libsvm_sparse.cpython-311-darwin.so`
- `sklearn/svm/_newrand.cpython-311-darwin.so`
- `sklearn/tree/_criterion.cpython-311-darwin.so`
- `sklearn/tree/_partitioner.cpython-311-darwin.so`
- `sklearn/tree/_splitter.cpython-311-darwin.so`
- `sklearn/tree/_tree.cpython-311-darwin.so`
- `sklearn/tree/_utils.cpython-311-darwin.so`
- `sklearn/utils/_cython_blas.cpython-311-darwin.so`
- `sklearn/utils/_fast_dict.cpython-311-darwin.so`
- `sklearn/utils/_heap.cpython-311-darwin.so`
- `sklearn/utils/_isfinite.cpython-311-darwin.so`
- `sklearn/utils/_openmp_helpers.cpython-311-darwin.so`
- `sklearn/utils/_random.cpython-311-darwin.so`
- `sklearn/utils/_seq_dataset.cpython-311-darwin.so`
- `sklearn/utils/_sorting.cpython-311-darwin.so`
- `sklearn/utils/_typedefs.cpython-311-darwin.so`
- `sklearn/utils/_vector_sentinel.cpython-311-darwin.so`
- `sklearn/utils/_weight_vector.cpython-311-darwin.so`
- `sklearn/utils/arrayfuncs.cpython-311-darwin.so`
- `sklearn/utils/murmurhash.cpython-311-darwin.so`
- `sklearn/utils/sparsefuncs_fast.cpython-311-darwin.so`

#### soxr 1.0.0 · LGPL-2.1-or-later

- `soxr/soxr_ext.cpython-311-darwin.so`
