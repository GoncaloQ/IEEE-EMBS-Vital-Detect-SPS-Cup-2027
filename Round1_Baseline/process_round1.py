import scipy
import os
import pandas as pd
import numpy as np
from filters import *
import matplotlib.pyplot as plt
import csv
from pathlib import Path

from channels_forehead import signal_extraction_main_forehead
from channels_cheeks import signal_extraction_main_cheeks
from metrics import calculate_metrics, write_to_csv, bland_altman_plot

# Fourier Transform to get the most relevant frequencies of the signal
def ffourier_transform(signal, fps=60):

   n_fft = 120*fps
   length = len(signal)
   # Comprimento final após zero-padding (nunca menor que o sinal original)
   if n_fft is None or n_fft < length:
      eff_n_fft = length
   else:
      eff_n_fft = int(n_fft)

   # FFT sem janela de Hann (apenas sinal original + zeros até eff_n_fft)
   fourier = scipy.fft.fft(signal, n=eff_n_fft)

   # freq_array alinhado exatamente com os eff_n_fft pontos de fourier
   freq_array = scipy.fft.fftfreq(eff_n_fft, d=1.0 / fps)

   return fourier, freq_array

def detect_peaks(signal, time_array):
   indexes, _ = scipy.signal.find_peaks(signal, prominence=0.1)
   timestamp_peaks = [time_array[i] for i in indexes]
   return timestamp_peaks

def filter_plausible_peaks(peaks, min_delta, max_delta):
   mask = (peaks >= min_delta) & (peaks <= max_delta)
   delta_t = peaks[mask]
   return delta_t

# Returns value of heart rate for a computed Fourier transform
def get_hr_bpm(signal, fps=60):
    fourier, freq_array = ffourier_transform(signal, fps)
    idx = np.abs(fourier).argmax()
    hr = freq_array[idx]*60
    return hr

def sliding_window(signal, fps=60, window_size_seconds=10, step_size_seconds=1):
   window_size_frames = window_size_seconds*fps
   step_size_frames = step_size_seconds*fps

   samples = len(signal)

   if samples < window_size_frames:
      return []

   n_windows = (samples-window_size_frames)//step_size_frames + 1
   shape = (n_windows, window_size_frames)
   strides = (signal.strides[0] * step_size_frames, signal.strides[0])
    
   windows = np.lib.stride_tricks.as_strided(signal, shape=shape, strides=strides)
   time = np.array([(i * step_size_frames + window_size_frames / 2) / fps for i in range(n_windows)])
   return windows, time

def extract_hr_signal(signal, fps=60, mode="fft", window_time_seconds=10):
       
   hr = []

   if mode == "fft":
      windows, time = sliding_window(signal, fps, window_size_seconds=window_time_seconds)
      for window in windows:
         hr.append(get_hr_bpm(window, fps))

   if mode == "peak_detection":
      windows, time = sliding_window(signal, fps, window_size_seconds=window_time_seconds)
      t = []
      for window in windows:
            win_time = np.arange(len(window), dtype=float) / float(fps)
            timestamp_peaks = detect_peaks(window, win_time)
            delta_t = np.diff(timestamp_peaks)
            delta_t = filter_plausible_peaks(delta_t, min_delta=0.5, max_delta=1.50)
            hr.append(60/np.mean(delta_t))

   return time, hr

# -------------------------------------- TEST --------------------------------------
# Test single video (target_video) - outputs raw signal, filtered signal, FFT result and estimated HR signal
# Computes evaluation metrics for that video

def main():

    target_video = 'target_video.avi'
    results_dir = Path("Results")
    results_dir.mkdir(parents=True, exist_ok=True)

    #---------------------------------
    # 1. Signal extraction from video
    #---------------------------------
    green_forehead, fps = signal_extraction_main_forehead(target_video, 'g')
    green_cheeks, fps = signal_extraction_main_cheeks(target_video, 'g')
    
    green_forehead = green_forehead[fps*5::]
    green_cheeks = green_cheeks[fps*5::]

    time_video = [fps*5 + (i/fps) for i in range(len(green_forehead))]
    print(f"fps: {fps}")

    # Cheeks - raw signal
    plt.figure(figsize=(15,5))
    plt.plot(time_video, green_cheeks, linestyle='-', marker='o', color="green")
    plt.title("Green Cheeks")
    plt.xlabel("Time (s)")
    plt.ylabel("Channel intensity")
    plt.grid(True)
    plt.savefig(results_dir / "raw_cheeks.png")
    plt.close()

    # Forehead
    plt.figure(figsize=(15,5))
    plt.plot(time_video, green_forehead, linestyle='-', marker='o', color="green")
    plt.title("Green Forehead")
    plt.xlabel("Time (s)")
    plt.ylabel("Channel intensity")
    plt.grid(True)
    plt.savefig(results_dir / "raw_forehead.png")
    plt.close()

    #--------------
    # 2. Filtering
    #--------------
    # Detrending filter - raw signal
    fc = 0.2
    lmbda = (fps/(2 * np.pi * fc))**2
    detrended_signal_forehead = smoothness_priors_detrend(green_forehead, lmbda)
    detrended_signal_cheeks = smoothness_priors_detrend(green_cheeks, lmbda)

    # Band-pass filter definition
    fc = [0.85, 3.0]
    N = 6
    filtered_signal_forehead = band_pass_butter_filtering(detrended_signal_forehead, fps, fc, N)
    filtered_signal_cheeks = band_pass_butter_filtering(detrended_signal_cheeks, fps, fc, N)

    plt.figure(figsize=(10,5))
    plt.plot(time_video, filtered_signal_forehead, linestyle='-', color="green")
    plt.title("Filtered Green Channel Forehead")
    plt.xlabel("Time (s)")
    plt.ylabel("Mean green intensity")
    plt.grid(True)
    plt.savefig(results_dir / "filtered_forehead.png")
    plt.close()

    plt.figure(figsize=(10,5))
    plt.plot(time_video, filtered_signal_cheeks, linestyle='-', color="green")
    plt.title("Filtered Green Channel Cheeks")
    plt.xlabel("Time (s)")
    plt.ylabel("Mean green intensity")
    plt.grid(True)
    plt.savefig(results_dir / "filtered_cheeks.png")
    plt.close()

    #------------------------------
    # 3.1 Dominant HR - Simple FFT
    #------------------------------
   #  fourier_forehead, freq_array_forehead = ffourier_transform(filtered_signal_forehead, fps)
   #  fourier_cheeks, freq_array_cheeks = ffourier_transform(filtered_signal_cheeks, fps)

   #  plt.figure(figsize=(10,5))
   #  plt.plot(freq_array_forehead, np.abs(fourier_forehead), linestyle='-', marker='o', color="green")
   #  plt.title("Fourier Transform Green Channel Forehead")
   #  plt.xlabel("Frequency (Hz)")
   #  plt.ylabel("Magnitude")
   #  plt.grid(True)
   #  plt.savefig(results_dir / "forehead_fft.png")
   #  plt.close()

   #  plt.figure(figsize=(10,5))
   #  plt.plot(freq_array_cheeks, np.abs(fourier_cheeks), linestyle='-', marker='o', color="green")
   #  plt.title("Fourier Transform Green Channel Cheeks")
   #  plt.xlabel("Frequency (Hz)")
   #  plt.ylabel("Magnitude")
   #  plt.grid(True)
   #  plt.savefig(results_dir / "cheeks_fft.png")
   #  plt.close()

   #  # heart rate
   #  hr_f = get_hr_bpm(filtered_signal_forehead, fps=fps)
   #  print(f"Heart Rate (forehead): {hr_f:.2f} BPM")
   #  hr_c = get_hr_bpm(filtered_signal_cheeks, fps=fps)
   #  print(f"Heart Rate (cheeks): {hr_c:.2f} BPM")

    #--------------------------------------------------
    # 3.2 HR signal extraction - FFT to sliding window
    #--------------------------------------------------

    time, hr_forehead = extract_hr_signal(filtered_signal_forehead, fps=fps, mode="fft", window_time_seconds=10)
    time_c, hr_cheeks = extract_hr_signal(filtered_signal_cheeks, fps=fps, mode="fft", window_time_seconds=10)

    hr_forehead = median_filter(hr_forehead, 7)
    hr_cheeks = median_filter(hr_cheeks, 7)

    cut_sec = 5.0
    time = (np.asarray(time, dtype=float) + cut_sec)

    # Export processed HR signals to CSV
    cheeks_df = pd.DataFrame({
        "hr_cheeks_bpm": hr_cheeks,
    })
    forehead_df = pd.DataFrame({
        "hr_forehead_bpm": hr_forehead,
    })

    cheeks_df.to_csv(results_dir / "processed_signal.csv", index=False)
    forehead_df.to_csv(results_dir / "processed_signal_forehead.csv", index=False)

    plt.figure(figsize=(10,5))
    plt.plot(time, hr_forehead, linestyle='-', color="green")
    plt.title("HR signal - Forehead")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (BPM)")
    plt.grid(True)
    plt.savefig(results_dir / "hr_forehead.png")
    plt.close()


    plt.figure(figsize=(10,5))
    plt.plot(time, hr_cheeks, linestyle='-', color="green")
    plt.title("HR signal - Cheeks")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (BPM)")
    plt.grid(True)
    plt.savefig(results_dir / "hr_cheeks.png")
    plt.close()

    #---------------
    # 4. Evaluation
    #---------------
    # Import and sample Ground Truth
    with open("gtdump.xmp", "r") as f:
       reader = csv.reader(f)
       time_gt_ms, hr_gt, _, _ = [list(c) for c in zip(*reader)]

    plt.figure()
    plt.plot(time_gt_ms, hr_gt)
    plt.savefig(results_dir / "gt.png")
    plt.close()

    # Export reference (ground truth) signal to CSV
    reference_df = pd.DataFrame({
        "hr_gt_bpm": hr_gt,
    })
    reference_df.to_csv(results_dir / "reference_signal.csv", index=False)

    # Interpolate high-res values onto the low-res timestamps
    time = [i * 1000 for i in time]
    time = np.asarray(time, dtype=float)
    time_gt_ms = np.asarray(time_gt_ms, dtype=float)
    hr_gt = np.asarray(hr_gt, dtype=float)
    gt = np.interp(time, time_gt_ms, hr_gt)

    print(f"Average HR (GT): {np.mean(gt):.2f} BPM")

    plt.figure()
    plt.plot(time_gt_ms, hr_gt)
    plt.plot(time, gt)
    plt.plot(time, hr_forehead)
    plt.plot(time, hr_cheeks)
    plt.legend(["Ground Truth (GT)", "GT aligned", "Forehead", "Cheeks"])
    plt.title("GT and Estimation signal comparison")
    plt.xlabel("Time (ms)")
    plt.ylabel("Frequency (BPM)")
    plt.grid(True)
    plt.savefig("Results/gt_aligned.png")
    plt.ylim([50,120])
    plt.savefig("Results/gt_aligned_scale.png")
    plt.close()

    # Compute evaluation metrics
    save_path = "Results/eval_report.xlsx"

    #Forehead
    eval_report_forehead = calculate_metrics(hr_forehead, gt)
    print("Forehead")
    for k in eval_report_forehead.keys():
       print(f"{k}: {eval_report_forehead[k]}")

    df_forehead = pd.DataFrame(
       list(eval_report_forehead.items()), columns=["Metric", "Value"]
    )

    # Cheeks
    eval_report_cheeks = calculate_metrics(hr_cheeks, gt)
    print("\nCheeks")
    for k, v in eval_report_cheeks.items():
       print(f"{k}: {v}")
    df_cheeks = pd.DataFrame(
       list(eval_report_cheeks.items()), columns=["Metric", "Value"]
    )

    # Save results to the same file
    with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
       df_forehead.to_excel(writer, index=False, sheet_name="Forehead")
       df_cheeks.to_excel(writer, index=False, sheet_name="Cheeks")

    plt.figure()
    bland_altman_plot(hr_forehead, gt)
    plt.ylabel("Difference")
    plt.xlabel("Average")
    plt.ylim([-6,3])
    plt.title("Bland Altman Plot - Forehead")
    plt.savefig(results_dir / "bland_altman_forehead")
    plt.close()

    plt.figure()
    bland_altman_plot(hr_cheeks, gt)
    plt.ylabel("Difference")
    plt.xlabel("Average HR (bpm)")
    plt.ylim([-6,3])
    plt.title("Bland Altman Plot - Cheeks")
    plt.savefig(results_dir / "bland_altman_cheeks")
    plt.close()



if __name__ == "__main__":
   main()