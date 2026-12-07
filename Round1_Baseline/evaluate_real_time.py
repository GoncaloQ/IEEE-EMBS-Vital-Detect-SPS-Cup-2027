import csv
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from filters import median_filter
from metrics import bland_altman_plot, calculate_metrics
from real_time_channels_cheeks import signal_extraction_main_cheeks
from real_time_hr_extraction import process_buffer


def extract_hr_sliding_buffer(
    channel_means: np.ndarray,
    timestamps_ms: np.ndarray,
    fps: float,
    mode: str = "fft",
    warmup_seconds: int = 5,
    buffer_seconds: int = 10,
    step_seconds: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs the causal sliding-buffer HR estimator over extracted frame means."""
    warmup_frames = int(round(warmup_seconds * fps))
    win_frames = int(round(buffer_seconds * fps))
    step_frames = max(1, int(round(step_seconds * fps)))

    sig = channel_means[warmup_frames:]
    ts = timestamps_ms[warmup_frames:]

    hr_history = deque(maxlen=7)
    est_times_sec, est_hr_bpm = [], []

    for end_idx in range(win_frames, len(sig) + 1, step_frames):
        sig_win = sig[end_idx - win_frames : end_idx].copy()
        ts_win = ts[end_idx - win_frames : end_idx]

        zero_mask = sig_win == 0
        if np.all(zero_mask):
            continue
        if np.any(zero_mask):
            valid_idx = np.where(~zero_mask)[0]
            sig_win = np.interp(np.arange(len(sig_win)), valid_idx, sig_win[valid_idx])

        hr_val = process_buffer(sig_win, ts_win, fps, mode=mode)
        if hr_val is not None and 40.0 <= hr_val <= 200.0:
            hr_history.append(hr_val)
            hist_arr = np.array(hr_history, dtype=float)
            if len(hist_arr) >= 3:
                k = len(hist_arr) if len(hist_arr) % 2 == 1 else len(hist_arr) - 1
                smoothed_hr = float(median_filter(hist_arr, k)[-1])
            else:
                smoothed_hr = hr_val

            # Center timestamp of the 10s window (matches sliding_window in process_round1.py)
            center_sec = (ts_win[-1] / 1000.0) - (buffer_seconds / 2.0)
            est_times_sec.append(center_sec)
            est_hr_bpm.append(smoothed_hr)

    return np.array(est_times_sec, dtype=float), np.array(est_hr_bpm, dtype=float)


def evaluate_against_gt(
    time_sec: np.ndarray,
    hr_cheeks: np.ndarray,
    gt_path: str = "gtdump.xmp",
    results_dir: Path = Path("Results"),
) -> None:
    """Exports CSVs, plots, and evaluation metrics matching process_round1.py."""
    results_dir.mkdir(parents=True, exist_ok=True)

    if len(hr_cheeks) == 0:
        raise ValueError(
            "No valid HR windows were extracted. Check that the video is longer than "
            "(warmup_seconds + buffer_seconds) and that timestamps_ms uses video FPS time."
        )

    pd.DataFrame({"hr_cheeks_bpm": hr_cheeks}).to_csv(results_dir / "processed_signal.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(time_sec, hr_cheeks, linestyle="-", color="green")
    plt.title("HR signal - Cheeks")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (BPM)")
    plt.grid(True)
    plt.savefig(results_dir / "hr_cheeks.png")
    plt.close()

    with open(gt_path, "r") as f:
        time_gt_ms, hr_gt, _, _ = [list(c) for c in zip(*csv.reader(f))]

    time_gt_ms = np.asarray(time_gt_ms, dtype=float)
    hr_gt = np.asarray(hr_gt, dtype=float)

    pd.DataFrame({"hr_gt_bpm": hr_gt}).to_csv(results_dir / "reference_signal.csv", index=False)

    time_ms = time_sec * 1000.0
    gt_aligned = np.interp(time_ms, time_gt_ms, hr_gt)

    plt.figure()
    plt.plot(time_gt_ms, hr_gt)
    plt.plot(time_ms, gt_aligned)
    plt.plot(time_ms, hr_cheeks)
    plt.legend(["Ground Truth (GT)", "GT aligned", "Cheeks"])
    plt.title("GT and Estimation signal comparison")
    plt.xlabel("Time (ms)")
    plt.ylabel("Frequency (BPM)")
    plt.grid(True)
    plt.savefig(results_dir / "gt_aligned.png")
    plt.ylim([50, 120])
    plt.savefig(results_dir / "gt_aligned_scale.png")
    plt.close()

    eval_report = calculate_metrics(hr_cheeks, gt_aligned)
    print("Cheeks Evaluation Metrics:")
    for k, v in eval_report.items():
        print(f"  {k}: {v}")

    df_cheeks = pd.DataFrame(list(eval_report.items()), columns=["Metric", "Value"])
    with pd.ExcelWriter(results_dir / "eval_report.xlsx", engine="openpyxl") as writer:
        df_cheeks.to_excel(writer, index=False, sheet_name="Cheeks")

    plt.figure()
    bland_altman_plot(hr_cheeks, gt_aligned)
    plt.ylabel("Difference")
    plt.xlabel("Average HR (bpm)")
    plt.ylim([-6, 3])
    plt.title("Bland Altman Plot - Cheeks")
    plt.savefig(results_dir / "bland_altman_cheeks.png")
    plt.close()


def main():
    repo_dir = Path(__file__).resolve().parent
    target_video = repo_dir/"target_video.mp4"
    gt_file = repo_dir/"gtdump.xmp"
    results_dir = Path('Results')

    green_cheeks, timestamps_ms, fps = signal_extraction_main_cheeks(
        input_camera=str(target_video),
        input_channel="g",
        show_preview=False,
        override_fps=None,  # Uses native video FPS automatically (e.g., 60.0)
        log_stats=False,
    )

    time_sec, hr_cheeks = extract_hr_sliding_buffer(
        channel_means=green_cheeks,
        timestamps_ms=timestamps_ms,
        fps=fps,
        mode="fft",
        warmup_seconds=5,
        buffer_seconds=10,
        step_seconds=1.0,
    )

    evaluate_against_gt(
        time_sec=time_sec,
        hr_cheeks=hr_cheeks,
        gt_path=gt_file,
        results_dir=results_dir,
    )


if __name__ == "__main__":
    main()