# Vital Detect — IEEE EMBS SPS Cup 2027: FaceVitals

## Project Overview

Vital Detect is the IEEE EMBS UP Student Branch team's research project for the
IEEE SPS Cup 2027 — FaceVitals. It investigates non-invasive vital-sign estimation
from facial RGB video using remote photoplethysmography (rPPG).

Current work includes offline heart-rate (HR) processing, a webcam prototype, a baseline
recording and robustness experiments. SpO₂/blood pressure are future work; clinical validation is not established.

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

The offline script selects FFT; Peak Detection is also available. Webcam tracking is asynchronous;
EVM and adverse-condition transforms remain separate experiments.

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
│   ├── target_video.mp4                   # Git LFS
│   ├── reference_signal.csv               # Final paired reference
│   ├── processed_output.csv               # Final per-ROI HR estimates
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

`process_round1.py` orchestrates ROIs (`channels_*.py`), filters and metrics; `utils.py`
acquires the model. `real_time_*.py` handle webcam extraction/HR; `dataset.py`, `video.py`,
`evaluate.py` and `reporting.py` provide Dataset 2 evaluation. `notes.txt` records TODOs.

## Installation and Requirements

Use Python 3.11 as a starting point (declared range **3.10–3.12**). From the root, in Bash/Zsh:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
python -c "from Round1_Baseline.utils import download_model_if_missing; download_model_if_missing('Round1_Baseline/face_landmarker.task')"
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1`. The install includes pandas/openpyxl.

| Python dependency | Declared constraint |
| --- | --- |
| NumPy / SciPy | `>=1.26,<2.0` / `==1.14.1` |
| opencv-contrib-python | `>=4.10,<4.12` |
| MediaPipe / Matplotlib | `==0.10.21` / `>=3.8,<3.11` |
| pandas / openpyxl | `>=2.2,<3` / `>=3.1,<4` |
| pytest / Ruff, via the test extra | `>=8.3,<9` / `>=0.11,<0.12` |

The command downloads the version-1 float16 model if absent; pre-provision it offline.
Use one OpenCV distribution and retain `pip freeze`, Git revision and parameters.

Also required: Git LFS for MAT/MP4 (`brew install git-lfs` on macOS); FFmpeg **and FFprobe**
on `PATH` for Python transformations; webcam/display permissions; MATLAB with Image Processing
Toolbox for resizing and Computer Vision Toolbox for occlusion; Jupyter for the notebook.

## Dataset

[UBFC-rPPG Dataset 1](https://sites.google.com/view/ybenezeth/ubfcrppg) contains
**eight videos**. Keep matching files together, for example
`/path/to/DATASET_1/11-gt/vid.avi` and `/path/to/DATASET_1/11-gt/gtdump.xmp`.

Dataset 1 `gtdump.xmp` is headerless CSV: **timestamp (ms), HR (BPM), SpO₂ (%), contact PPG**.
These are reference measurements, not inputs to the RGB estimator.

Dataset 2 has 42 shared videos: `subject<number>/vid.avi` and `ground_truth.txt`
(three rows: PPG, sensor HR, time in **seconds**). `dataset.py` targets this format;
automated evaluation of Dataset 1's eight videos is not implemented.

Only the selected submission video is tracked via LFS; keep other raw/experimental videos outside Git.
Use the official research download, cite the dataset paper and respect redistribution permissions.

For **Dataset 2 only**, run from the repository root with a new output directory:

```bash
python -m Round1_Baseline.evaluate --data-dir /path/to/DATASET_2 --output-dir outputs/dataset2 --model-path Round1_Baseline/face_landmarker.task
```

Defaults use `process_round1.extract_hr`: green cheeks, 0.1-Hz detrending, 1–2 Hz/order-3
bandpass, one HR per recording plus 15-second windows/5-second stride. Timestamp resampling
and interval-mean reference HR differ from the demo/MAT; there is no initial discard or
median filter. Outputs: per-video/window/failure CSVs, configuration/metrics JSON, three plots
and a report. See the [evaluation protocol](docs/evaluation_protocol.md) and its caveats below.

## Offline Heart Rate Estimation

The matching `target_video.mp4` and `gtdump.xmp` are present in `Round1_Baseline/`;
retrieve the video via LFS and install `face_landmarker.task` before running.

From the repository root, with the environment activated:

```bash
cd Round1_Baseline
python process_round1.py
```

Paths are relative to this directory. The script processes both ROIs; it has no configuration CLI or MAT export.

| Parameter | Current offline script | Current MAT baseline |
| --- | --- | --- |
| ROI / channel | Forehead and bilateral cheeks / green | Same, with separate results |
| Initial removal | First `5 × fps` signal samples | 140 samples; all video frames retained |
| Detrending | `lambda = (fps / (2*pi*0.2))**2` | Same formula |
| Butterworth band / order | 0.85–3 Hz / 6; `sosfiltfilt` | Same |
| Selected estimator | FFT | FFT |
| Window / step | 10 s / 1 s | 10 s / 1 s |
| Median kernel | 7, with zero padding | Same |

FFT pads to `max(len(signal), int(120*fps))`, without Hann windowing. Peak Detection uses
prominence 0.1 and intervals of 0.5–1.5 s. Offline FPS is truncated (fallback 30); HR centres
receive a five-second offset. The window helper handles fractional FPS and empty short traces.

On successful completion, `Results/` contains:

| Output | Contents |
| --- | --- |
| `processed_signal.csv` | Cheek HR, column `hr_cheeks_bpm` |
| `processed_signal_forehead.csv` | Forehead HR, column `hr_forehead_bpm` |
| `reference_signal.csv` | Original-rate HR, column `hr_gt_bpm`, not the paired reference |
| `eval_report.xlsx` | Metrics in `Forehead` and `Cheeks` sheets |
| 11 PNG figures | Raw/filtered signals, HR, ground truth, aligned comparisons and Bland–Altman plots |

**These three intermediate CSVs lack timestamps; reruns can overwrite them.** They are separate
from the final paired CSVs in `Round1_Baseline/` (see Competition Submission). Archive results by recording.
The team successfully ran this video on Apple M4/Python 3.11: 2,300 frames, 68 HR estimates
per ROI, matching MAT metrics and all outputs above. Standalone FFT plotting remains commented out.

## Real-Time Heart Rate Estimation

From the repository root, after activation:

```bash
cd Round1_Baseline
python real_time_channels_cheeks.py
# Alternatively, include live HR estimation:
python real_time_hr_extraction.py
```

Both use camera 0 and green cheeks; press **Q** to stop. Requested capture is 640×480/30 FPS,
with 320×240 inference, GPU/CPU fallback and a 10-second buffer; actual device settings may differ.

HR uses a **5-second warm-up plus 10 seconds of post-warm-up samples**, updating every
**1 second** when available. It resamples uniformly, applies the offline filters/FFT and
median-filters up to seven recent HR values; the session average covers that history only.
**No clinical validation or full video/reference/submission-CSV recording is provided.**

## MATLAB Baseline File

`Round1_Baseline/Round1_Baseline_None.mat` is stored through **Git LFS**:
**1,152,295,836 bytes (~1.15 GB)**, using lossless DEFLATE-compressed MAT Level 5.
`target_video.mp4` also uses LFS: **614,530,909 bytes (~615 MB)**. With
[Git LFS installed](https://git-lfs.com/), retrieve both files:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/GoncaloQ/IEEE-EMBS-Vital-Detect-SPS-Cup-2027.git
cd IEEE-EMBS-Vital-Detect-SPS-Cup-2027
git lfs install --local
git lfs pull --include="Round1_Baseline/Round1_Baseline_None.mat,Round1_Baseline/target_video.mp4" --exclude=""
```

The download totals ~1.77 GB; cached objects are reused. `.gitignore` exempts only
`Round1_Baseline/{target_video.mp4,reference_signal.csv,processed_output.csv}` from its
general video/CSV rules; other recordings/results remain ignored. The MAT is already tracked.
Materialise its LFS pointer before loading these six variables:

| Variable | Contents |
| --- | --- |
| `facial_video` | Raw RGB frames, `uint8 [480, 640, 3, 2300]` |
| `roi_data` | Forehead polygons, cheek hulls/counts, detection flags and timestamps |
| `reference_signal` | Sensor HR, timestamps, contact PPG, SpO₂ and paired reference HR |
| `processed_signal` | `forehead`/`cheeks`: HR before/after median filtering, RGB means, intermediate signals and window coordinates |
| `metrics` | Per-ROI MAE, RMSE, Pearson r and Bland–Altman statistics |
| `params` | Metadata, scientific configuration, hashes and generation provenance |

The inspected recording is **Dataset 1, `11-gt`: 2,300 frames at 640×480/28.671786 FPS**.
The FFT configuration above uses **28 algorithm FPS** and yields **68 estimates per ROI**,
at nominal centres **10–77 s**. Discarding 140 signal samples leaves 2,160; all RGB frames
and full-recording means remain. The other five variables are `1×1` structures; ROIs use
1-based `(x,y)`, `[frame, vertex, xy]` order and cheek hull counts. Reference pairs use the
offset-adjusted nominal centres (`timestamp_s`), matching `main()`; `source_*` fields retain decoder times.

Descriptive metrics for **this recording only**, using 68 post-median HR/reference pairs:

| ROI | MAE (BPM) | RMSE (BPM) | Pearson r | Bias (BPM) | 95% limits of agreement (BPM) |
| --- | --- | --- | --- | --- | --- |
| Forehead | 2.8015 | 3.0876 | 0.7623 | −2.7868 | [−5.4116, −0.1620] |
| Cheeks | 2.8309 | 3.1077 | 0.7950 | −2.8309 | [−5.3628, −0.2990] |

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

The team successfully opened and validated this MAT in MATLAB; SciPy checks also confirm signals, pairing and metrics.
Loading RGB requires ~2.12 GB plus overhead; Level 5 lacks v7.3-style partial access.

## Evaluation Metrics

`metrics.calculate_metrics` compares finite, equally sized HR arrays. For `d = estimate - reference`,
**MAE** is mean `abs(d)`; **RMSE** is `sqrt(mean(d²))`; **Pearson r** measures linear association.
**Bland–Altman** reports mean `d` ± 1.96 sample SD (`ddof=1`). Errors/limits are in BPM.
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
  Add `--benchmark C4 C5` to the Dataset 2 command, choosing a new output directory.
  FFprobe verifies encoding/timing; scientific performance remains unvalidated.
- **EVM:** from `Round1_Baseline/`, `python evm.py` reads `target_video.mp4` and writes
  `output_evm.mp4` using 0.4–2 Hz, amplification 40 and three pyramid levels.
  Script/notebook experiments are separate from HR extraction; accuracy gains are unvalidated.

## Competition Submission

All five baseline files required by Section 1.2 are present in `Round1_Baseline/`:

| Required name | Current status |
| --- | --- |
| `Round1_Baseline_None.mat` | Present through LFS; capture/metadata limitations below |
| `process_round1.py` (Python counterpart to `process_round1.m`) | Executed successfully on the selected recording |
| `target_video.mp4` | Matching 2,300-frame video, tracked through LFS |
| `reference_signal.csv` | Final columns: `timestamp_s`, `hr_gt_bpm` |
| `processed_output.csv` | Final columns: `timestamp_s`, `hr_forehead_bpm`, `hr_cheeks_bpm` |

Both final CSVs contain **68 finite observations**, at **10–77 s in one-second steps**;
timestamps, reference/estimated HR and recalculated metrics match the MAT. They are separate
from the untimestamped `Results/` exports. The two-ROI output layout is a team convention;
the regulations do not specify these columns, and organiser approval is not established.
Changing the recording does not regenerate the MAT/final CSVs. The technical report and
evidence for at least two constraints still need confirmation; file presence alone does not complete submission.

## Testing and Validation

From the repository root:

```bash
python -m Round1_Baseline.evaluate --help
ruff check Round1_Baseline tests
python -m pytest -q
```

CI is configured for Linux Python 3.11/3.12 and macOS 3.11. The
[verified run 47708489073](https://github.com/GoncaloQ/IEEE-EMBS-Vital-Detect-SPS-Cup-2027/actions/runs/47708489073),
for commit `eb3aea3640f7c887c97b56c84417d2c2bd6ca3a5`, passed Evaluator CLI, Ruff and **91 tests in each environment**.
Tests cover synthetic videos, controlled landmarks, exports, fractional FPS, short traces,
metrics, timing and transformations; FFmpeg tests skip if tools are absent. Passing CI
confirms software integration. The team's real-video/MATLAB checks validate this recording,
not the entire eight-video dataset or clinical performance.

## Current Limitations

- **Signals/live capture:** integer FPS/detector clocks differ from source timing. Offline
  face-loss samples become zeros; live interpolation has no maximum-gap policy and checks
  only an upper 200-BPM bound. Full offline filtering needs sufficient samples; invalid crops/
  detector failures need better handling. Signed FFT can select negative HR. Hardware clock
  alignment, latency and drift remain unverified.
- **Metrics:** `bland_altman_plot` uses population SD (`ddof=0`), so plotted limits
  can differ from `calculate_metrics`, which uses sample SD.
- **MAT baseline:** VGA/28.67 FPS is below the required ideal HD/30-FPS baseline.
  Illuminance, distance, Fitzpatrick type and age are `NaN` (unknown); `None` is not
  capture certification. The nominal five-second discard is ~4.883 source seconds.
  Provenance retains historical scripts/machine-specific paths; there is no maintained regeneration CLI.
- **Experiments:** exact MATLAB resizing can upscale/distort inputs. Occlusion coverage
  is unmeasured; its file declares `generate_partial_occl_video` under a different name
  with trailing example statements. EVM buffers reduced-scale images in memory.
  Webcam/EVM/MATLAB robustness and clinical performance remain unvalidated.
- **Environment and documentation:** MediaPipe may need macOS graphics access; Linux CI
  starts PulseAudio for imports. Python 3.10 is not in the CI matrix. ARM64 wheel caveats
  and historical results are in [cleanup results](docs/cleanup_results.md). The
  [evaluation protocol](docs/evaluation_protocol.md) retains historical module/default/encoding
  descriptions; the [cleanup plan](docs/cleanup_plan.md) describes an older revision.

## References

- [FaceVitals official regulations](https://signalprocessingsociety.org/sites/default/files/2026-10/2027-SP-Cup-Official-Document-FaceVitals.pdf).
- [UBFC-rPPG dataset](https://sites.google.com/view/ybenezeth/ubfcrppg): Bobbia et al., “Unsupervised skin tissue segmentation for remote photoplethysmography,” *Pattern Recognition Letters*, 2017.
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python).
- Tarvainen et al., [“An advanced detrending method with application to HRV analysis”](https://doi.org/10.1109/10.979357), *IEEE TBME*, 2002.
- SciPy: [SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html), [peak detection](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html), [median filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.medfilt.html), [FFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html).
- Wu et al., [“Eulerian Video Magnification for Revealing Subtle Changes in the World”](https://people.csail.mit.edu/mrub/evm/), SIGGRAPH 2012; background for the experimental implementation.
