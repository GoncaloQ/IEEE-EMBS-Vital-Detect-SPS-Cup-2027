# Vital Detect — IEEE EMBS SPS Cup 2027: FaceVitals

## Project Overview

Vital Detect is the IEEE EMBS UP Student Branch team's research project for the
IEEE SPS Cup 2027 — FaceVitals. It investigates non-invasive vital-sign estimation
from facial RGB video using remote photoplethysmography (rPPG).

Current work includes offline heart-rate (HR) processing, a webcam prototype,
a real-recording baseline and experimental robustness tools. SpO₂ and blood-pressure
estimation are future work; clinical validation is not established.

## Competition Roadmap

The [official regulations](https://signalprocessingsociety.org/sites/default/files/2026-10/2027-SP-Cup-Official-Document-FaceVitals.pdf)
define **three rounds**, while this repository has four organisational directories:

| Official round | Objective | Development status |
| --- | --- | --- |
| 1 | HR from facial RGB video and robustness studies | Offline implementation, baseline artifact and webcam prototype |
| 2 | Joint HR + SpO₂ estimation | Future work |
| 3 | HR + SpO₂ + blood pressure, clinical validation and live demonstration | Future work |

Only `Round1_Baseline/` contains implementations. `Round2_HR_SpO2/`,
`Round3_Constrained/` and `Round4_FullSystem_Clinical/` contain only `.gitkeep`;
the last directory does not represent an official fourth round.

## Current Implementation

MediaPipe Face Landmarker tracks one face. Forehead/cheek masks produce mean RGB signals;
forehead tracking uses an HSV skin/hairline search, and cheeks use smoothed convex hulls.
Green signals undergo Smoothness Priors Detrending, Butterworth bandpass and HR estimation.

```mermaid
flowchart LR
    A["Recorded RGB video"] --> B["MediaPipe face landmarks"]
    B --> C["Forehead and cheek ROIs"]
    C --> D["Mean RGB; select green"]
    D --> E["Discard initial samples; detrend; bandpass"]
    E --> F["Sliding windows: FFT or peak detection"]
    F --> G["Median-filtered HR per ROI"]
    R["Matching timestamped ground truth"] --> H["Temporal pairing and metrics"]
    G --> H
    A -.-> X["Experimental: EVM or adverse-condition transforms"]
```

The offline script selects FFT; Peak Detection is also implemented. Webcam tracking
is asynchronous. EVM and adverse-condition transforms remain separate experiments.

## Repository Structure

```text
IEEE-EMBS-Vital-Detect-SPS-Cup-2027/
├── README.md
├── pyproject.toml
├── MANIFEST.in
├── .gitignore
├── .gitattributes
├── .github/workflows/tests.yml
├── Round1_Baseline/
│   ├── __init__.py
│   ├── process_round1.py
│   ├── channels_forehead.py
│   ├── channels_cheeks.py
│   ├── filters.py
│   ├── metrics.py
│   ├── utils.py
│   ├── real_time_channels_cheeks.py
│   ├── real_time_hr_extraction.py
│   ├── dataset.py
│   ├── video.py
│   ├── evaluate.py
│   ├── reporting.py
│   ├── robustness.py
│   ├── evm.py
│   ├── EVM_Option_1.ipynb
│   ├── generate_low_resolution_video.m
│   ├── generate_partial_occlusion_video.m
│   ├── gtdump.xmp
│   ├── notes.txt
│   └── Round1_Baseline_None.mat           # Git LFS
├── Round2_HR_SpO2/.gitkeep
├── Round3_Constrained/.gitkeep
├── Round4_FullSystem_Clinical/.gitkeep
├── docs/
│   ├── evaluation_protocol.md
│   ├── cleanup_plan.md
│   └── cleanup_results.md
└── tests/
    ├── conftest.py
    ├── test_baseline.py
    ├── test_metrics.py
    ├── test_pipeline.py
    ├── test_robustness.py
    ├── test_ubfc.py
    └── test_video_policy.py
```

`process_round1.py` orchestrates offline ROIs (`channels_*.py`), filters and metrics.
`utils.py` acquires the model; `real_time_*.py` handle webcam extraction and HR.
`dataset.py`, `video.py`, `evaluate.py` and `reporting.py` form the blocked Dataset 2
evaluation path. Other experiment modules are described below; `notes.txt` records TODOs.

## Installation and Requirements

Use Python 3.11 as a starting point (declared range **3.10–3.12**). From the root, in Bash/Zsh:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
python -m pip install pandas openpyxl
python -c "from Round1_Baseline.utils import download_model_if_missing; download_model_if_missing('Round1_Baseline/face_landmarker.task')"
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1`; **pandas/openpyxl are undeclared and unpinned**.

| Python dependency | Declared constraint |
| --- | --- |
| NumPy / SciPy | `>=1.26,<2.0` / `==1.14.1` |
| opencv-contrib-python | `>=4.10,<4.12` |
| MediaPipe / Matplotlib | `==0.10.21` / `>=3.8,<3.11` |
| pytest / Ruff, via the test extra | `>=8.3,<9` / `>=0.11,<0.12` |

The model command downloads the version-1 float16 model if absent, to the direct
scripts' expected working directory. Pre-provision it for offline use. Use one OpenCV
distribution, and retain `pip freeze`, the Git revision and experimental parameters.

Also required: Git LFS for the MAT file; FFmpeg **and FFprobe** on `PATH` for Python
transformations; webcam/display permissions for live preview; MATLAB with Image
Processing Toolbox for resizing and Computer Vision Toolbox for occlusion.
A Jupyter-compatible environment is optional for the notebook.

## Dataset

[UBFC-rPPG Dataset 1](https://sites.google.com/view/ybenezeth/ubfcrppg) contains
**eight videos**. Keep matching files together, for example
`/path/to/DATASET_1/11-gt/vid.avi` and `/path/to/DATASET_1/11-gt/gtdump.xmp`.

Dataset 1 `gtdump.xmp` is headerless, comma-separated text: **timestamp in
milliseconds, sensor HR in BPM, SpO₂ in percent, contact PPG**. Sensor values are
ground truth, not inputs to the RGB estimator.

Dataset 2 has 42 shared videos: `subject<number>/vid.avi` and `ground_truth.txt`,
with three rows: PPG, sensor HR and time in **seconds**. `dataset.py` targets that
format; automated evaluation of Dataset 1's eight videos is not implemented.

Keep raw videos outside Git; follow the provider's terms, check facial-image
redistribution restrictions and cite the dataset paper below.

## Offline Heart Rate Estimation

Place matching `target_video.mp4`, `gtdump.xmp` and `face_landmarker.task` in
`Round1_Baseline/`. If converting `vid.avi` to MP4, verify RGB values, frame counts
and timing. Always use ground truth from the same recording.

From the repository root, with the environment activated:

```bash
cd Round1_Baseline
python process_round1.py
```

Run from this directory: imports and paths are relative. There is no configuration
CLI; the script processes both ROIs and does not regenerate the archived MAT.

| Parameter | Current offline script | Archived MAT baseline |
| --- | --- | --- |
| ROI / channel | Forehead and bilateral cheeks / green | Same, with separate results |
| Initial removal | First `5 × fps` samples | None; full recording retained |
| Detrending | `lambda = (fps / (2*pi*0.2))**2` | Same formula |
| Butterworth band / order | 0.85–3 Hz / 6; `sosfiltfilt` | 1–2 Hz / 3 |
| Selected estimator | FFT | Peak Detection |
| Window / step | 10 s / 1 s | 10 s / 1 s |
| Median kernel | 7, with zero padding | 9, with zero padding |

FFT uses at least `120 × fps` points without a Hann window; Peak Detection uses
prominence 0.1 and intervals of 0.5–1.5 s. FPS is integer-truncated (fallback 30),
so window durations are nominal. Reference interpolation restores the five-second offset.

On successful completion, `Results/` contains:

| Output | Contents |
| --- | --- |
| `processed_signal.csv` | Cheek HR, column `hr_cheeks_bpm` |
| `processed_signal_forehead.csv` | Forehead HR, column `hr_forehead_bpm` |
| `reference_signal.csv` | Original-rate HR, column `hr_gt_bpm`, not the paired reference |
| `eval_report.xlsx` | Metrics in `Forehead` and `Cheeks` sheets |
| PNG figures | Raw/filtered signals, HR, ground truth, aligned comparisons and Bland–Altman plots |

**CSV exports lack timestamps and are not submission-ready; reruns can overwrite outputs.** Archive results by recording.
Standalone FFT-spectrum plotting is currently commented out.

## Real-Time Heart Rate Estimation

From the repository root, after activation, choose one prototype:

```bash
cd Round1_Baseline
python real_time_channels_cheeks.py
# Alternatively, include live HR estimation:
python real_time_hr_extraction.py
```

Both use camera 0, green-channel cheeks and preview; press **Q** to stop.
Capture requests 640×480/30 FPS, with 320×240 asynchronous landmark inference,
GPU/CPU fallback and a nominal 10-second buffer. Actual device settings may differ.

HR uses a **5-second warm-up plus 10 seconds of post-warm-up samples**, then updates
every **1 second** when the worker is available. It resamples uniformly, uses the
current offline detrending/bandpass and FFT defaults, and median-filters up to seven
recent HR values. The session average covers that history only.
**No clinical validation or full video/reference/submission-CSV recording is provided.**

## MATLAB Baseline File

`Round1_Baseline/Round1_Baseline_None.mat` is stored through **Git LFS**:
**1,152,142,872 bytes (~1.15 GB)**, using lossless DEFLATE-compressed MAT Level 5.
With [Git LFS installed](https://git-lfs.com/), retrieve it explicitly:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/GoncaloQ/IEEE-EMBS-Vital-Detect-SPS-Cup-2027.git
cd IEEE-EMBS-Vital-Detect-SPS-Cup-2027
git lfs install --local
git lfs pull --include="Round1_Baseline/Round1_Baseline_None.mat" --exclude=""
```

The `pull` downloads ~1.15 GB. Materialise the LFS pointer before loading these variables:

| Variable | Contents |
| --- | --- |
| `facial_video` | Raw RGB frames, `uint8 [480, 640, 3, 2300]` |
| `roi_data` | Forehead polygons, cheek hulls/counts, detection flags and timestamps |
| `reference_signal` | Sensor HR, timestamps, contact PPG, SpO₂ and paired reference HR |
| `processed_signal` | Per-ROI HR before/after median filtering, RGB means, filtered signals and window coordinates |
| `metrics` | Per-ROI MAE, RMSE, Pearson r and Bland–Altman statistics |
| `params` | Metadata, scientific configuration, hashes and generation provenance |

The inspected recording is **Dataset 1, `11-gt`: 2,300 frames at 640×480/28.671786 FPS**.
The archived 28-FPS Peak Detection configuration above yields **73 estimates per ROI**.
The other variables are `1×1` structures; ROIs use 1-based `(x,y)` and `[frame, vertex, xy]`
order with cheek hull counts. Reference pairing uses source-frame centres; algorithm times are retained.

From the repository root, inspect metadata and display a frame in MATLAB:

```matlab
f = fullfile('Round1_Baseline', 'Round1_Baseline_None.mat');
whos('-file', f)
S = load(f, 'params', 'roi_data', 'reference_signal', 'processed_signal', 'metrics');
disp(S.params)
V = load(f, 'facial_video');
image(V.facial_video(:,:,:,1)); axis image off
clear V
```

Loading the RGB array requires ~2.12 GB plus overhead; this encoding does not offer
v7.3-style efficient partial access. Native MATLAB execution remains unverified.

## Evaluation Metrics

`metrics.calculate_metrics` compares finite, equally sized HR arrays.
For `d = estimate - reference`, **MAE** is mean `abs(d)`, **RMSE** is
`sqrt(mean(d²))`, **Pearson r** measures linear association, and **Bland–Altman**
reports mean `d` ± 1.96 sample SD (`ddof=1`). Errors/limits are in BPM.
Correlation and limits need at least two pairs; Pearson also needs variation in both arrays.

Pair the same recording and physiological interval. Overlapping windows are correlated;
one recording cannot establish eight-video dataset performance or clinical accuracy.

## Robustness Experiments

- **MATLAB resolution:** `generate_low_resolution_video.m` resizes to VGA/QVGA and
  writes Uncompressed AVI at source FPS. From MATLAB in `Round1_Baseline/`:
  `generate_low_resolution_video('target_video.mp4','target_video_qvga.avi','QVGA')`.
- **MATLAB occlusion:** `generate_partial_occlusion_video.m` overlays a tracked lower-face
  polygon and writes Uncompressed AVI. **Check its layout issue before running**; see below.
- **Python C4/C5:** `robustness.py` provides aspect-preserving, non-upscaled FFV1 controls
  and H.264 experiments checked for ≤10 FPS and ≤500 kbps average stream/container bitrate.
  FFprobe verifies encoding/timing. **The Dataset 2 `--benchmark C4 C5` path is blocked.**
- **EVM:** from `Round1_Baseline/`, `python evm.py` reads `target_video.mp4` and writes
  `output_evm.mp4` using 0.4–2 Hz, amplification 40 and three pyramid levels.
  The script/notebook experiment is separate from the HR pipeline; accuracy gains are unvalidated.

## Competition Submission

Section 1.2 of the regulations requires the following corresponding files:

| Required name | Current status |
| --- | --- |
| `Round1_Baseline_None.mat` | Present through LFS; capture/metadata limitations below |
| `process_round1.m` or Python counterpart | `process_round1.py` exists |
| `target_video.mp4` | Expected input; not supplied as a tracked standalone video |
| `reference_signal.csv` | Generated under `Results/`, without timestamps or paired resampling |
| `processed_output.csv` | Not generated under this name; current output is `processed_signal.csv` plus a forehead CSV |

Internal MAT variables are separate from external CSV files. Names, timestamps, sampling
and configuration need reconciliation before submitting the bundle and technical report.
Changing the video does not update the existing MAT.

## Testing and Validation

From the repository root; **the evaluator currently fails at import**:

```bash
python -m Round1_Baseline.evaluate --help
ruff check Round1_Baseline tests
python -m pytest -q
```

CI is configured for Linux Python 3.11/3.12 and macOS 3.11. The
[last inspected run](https://github.com/GoncaloQ/IEEE-EMBS-Vital-Detect-SPS-Cup-2027/actions/runs/47581396472)
failed all three jobs on 5 December 2026 at the evaluator command; Ruff and pytest
were skipped. Tests cover synthetic videos, controlled landmarks, metrics, timing,
reporting and transformations; FFmpeg-dependent tests skip when tools are absent.
The real-recording MAT, synthetic tests and clinical validation are distinct evidence.

## Current Limitations

- **Evaluation/CI:** `evaluate.py` and tests retain the obsolete `hr_extraction` API;
  `extract_hr` is absent from `process_round1.py`. Import renaming alone is insufficient.
- **Signals and live capture:** integer FPS/detector clocks can differ from source timing.
  Offline face-loss samples become zeros; live interpolation has no maximum-gap policy
  and checks only an upper 200-BPM bound. Short signals, invalid crops and detector failures
  need better handling. Full signed-spectrum FFT selection can produce negative HR.
  Clock origins, latency, drift and reference coverage are not independently verified.
- **Metrics:** `bland_altman_plot` uses population SD (`ddof=0`), so plotted limits
  can differ from `calculate_metrics`, which uses sample SD.
- **MAT baseline:** VGA/28.67 FPS is below the ideal HD/30-FPS baseline.
  Illuminance, distance, Fitzpatrick type and age are `NaN` (unknown); `None` is not
  capture certification. Some serialization notes still describe uncompressed storage;
  there is no maintained MAT-regeneration CLI.
- **Experiments:** exact MATLAB resizing can upscale/distort inputs. Occlusion coverage
  is unmeasured; its file declares `generate_partial_occl_video` under a different name
  with trailing example statements. EVM buffers reduced-scale images in memory.
  Webcam/EVM/MATLAB robustness and clinical performance remain unvalidated.
- **Environment and documentation:** MediaPipe may need macOS graphics access; Linux CI
  starts PulseAudio for imports. Python 3.10 is not in the CI matrix. ARM64 wheel caveats
  and historical results are in [cleanup results](docs/cleanup_results.md).
  The [evaluation protocol](docs/evaluation_protocol.md) contains stale defaults/encoding
  descriptions; the [cleanup plan](docs/cleanup_plan.md) describes a historical revision.

## References

- [FaceVitals official regulations](https://signalprocessingsociety.org/sites/default/files/2026-10/2027-SP-Cup-Official-Document-FaceVitals.pdf).
- [UBFC-rPPG dataset](https://sites.google.com/view/ybenezeth/ubfcrppg): Bobbia et al., “Unsupervised skin tissue segmentation for remote photoplethysmography,” *Pattern Recognition Letters*, 2017.
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python).
- Tarvainen et al., [“An advanced detrending method with application to HRV analysis”](https://doi.org/10.1109/10.979357), *IEEE TBME*, 2002.
- SciPy: [SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html), [peak detection](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html), [median filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.medfilt.html), [FFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html).
- Wu et al., [“Eulerian Video Magnification for Revealing Subtle Changes in the World”](https://people.csail.mit.edu/mrub/evm/), SIGGRAPH 2012; background for the experimental implementation.
