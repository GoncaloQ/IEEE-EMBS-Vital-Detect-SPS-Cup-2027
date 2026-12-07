import threading
import time
import traceback
from collections import deque

import numpy as np

if __package__:
    from .filters import band_pass_butter_filtering, median_filter, smoothness_priors_detrend
    from .process_round1 import detect_peaks, filter_plausible_peaks, get_hr_bpm
    from .real_time_channels_cheeks import signal_extraction_main_cheeks
else:
    from filters import band_pass_butter_filtering, median_filter, smoothness_priors_detrend
    from process_round1 import detect_peaks, filter_plausible_peaks, get_hr_bpm
    from real_time_channels_cheeks import signal_extraction_main_cheeks


#signal Processing Functions from the pre-recorded video pipeline
#def ffourier_transform(signal, fps=30):
 #   fourier = scipy.fft.fft(signal)
  #  freq_array = scipy.fft.fftfreq(len(signal), 1.0 / fps)
   # return fourier, freq_array



def process_buffer(
    raw_signal: np.ndarray, timestamps_ms: np.ndarray, fps: float, mode: str = "fft"
) -> float | None:
    # interpolate onto a uniform time grid
    t_sec = (timestamps_ms - timestamps_ms[0]) / 1000.0 #starts at 0ms
    duration = t_sec[-1]
    if duration < 8.0:
        return None

    uniform_t = np.arange(0, duration, 1.0 / fps)
    uniform_signal = np.interp(uniform_t, t_sec, raw_signal)

    # detrending filter
    fc_detrend = 0.2
    lmbda = (fps / (2 * np.pi * fc_detrend)) ** 2
    detrended = smoothness_priors_detrend(uniform_signal, lmbda)

    # band-pass filter 
    fc_band = [0.85, 3]
    order = 6
    filtered = band_pass_butter_filtering(detrended, fps, fc_band, order)

    # heart rate estimation
    if mode == "fft":
        return float(get_hr_bpm(filtered, fps=fps))

    elif mode == "peak_detection":
        win_time = np.arange(len(filtered), dtype=float) / float(fps)
        timestamp_peaks = detect_peaks(filtered, win_time)
        delta_t = np.diff(timestamp_peaks)
        delta_t = filter_plausible_peaks(delta_t, min_delta=0.5, max_delta=1.50)
        if len(delta_t) == 0:
            return None
        return float(60.0 / np.mean(delta_t))

    return None



#real time buffer manager 
def main():
    WARMUP_SECONDS = 5
    BUFFER_SECONDS = 10
    UPDATE_INTERVAL_SEC = 1.0  #recompute HR every 1 second once 10s buffer is full
    ESTIMATION_MODE = "fft"    #choose "fft" or "peak_detection"

    hr_history = deque(maxlen=7)  # for median_filter smoothing across consecutive estimates
    latest_hr = None
    is_computing = False
    last_compute_time = 0.0
    start_time = None
    lock = threading.Lock()

    def compute_worker(sig_copy: np.ndarray, ts_copy: np.ndarray, fps: float):
        nonlocal latest_hr, is_computing
        try:
            # Interpolate over isolated 0.0 frames if face was briefly lost
            zero_mask = sig_copy == 0
            if np.mean(zero_mask)>0.25:
                print("[HR Warning] Insuficient face detectection in buffer.")
                return
            if np.any(zero_mask):
                valid_idx = np.where(~zero_mask)[0]
                sig_copy = np.interp(np.arange(len(sig_copy)), valid_idx, sig_copy[valid_idx])

            hr_val = process_buffer(sig_copy, ts_copy, fps, mode=ESTIMATION_MODE)
            if hr_val is not None and  hr_val <= 200.0:
                hr_history.append(hr_val)
                smoothed_hr = float(np.median(hr_history))
                with lock:
                    latest_hr = smoothed_hr
                print(f"[10s Buffer HR] Raw: {hr_val:.1f} BPM | Smoothed: {smoothed_hr:.1f} BPM")
            else:
                print(f"[HR Warning] Out-of-range or None HR value: {hr_val}")
        except Exception:
            print("[HR Thread Error]:")
            traceback.print_exc()
        finally:
            with lock:
                is_computing = False
                
    def on_frame_buffer_update(channel_means: deque, timestamps_ms: deque, fps: float) -> str:
        nonlocal is_computing, last_compute_time, start_time

        now = time.perf_counter()
        if start_time is None:
            start_time = now

        elapsed = now - start_time
        #skip first 5 seconds
        if elapsed < WARMUP_SECONDS:
            pct = int((elapsed / WARMUP_SECONDS) * 100)
            return f" | HR: Warmup ({pct}%)"

        # Measure time span in buffer 
        buf_duration_sec = (timestamps_ms[-1] - timestamps_ms[0]) / 1000.0 if len(timestamps_ms) > 1 else 0.0
        if buf_duration_sec < (BUFFER_SECONDS - 0.5):
            pct = min(99, int((buf_duration_sec / BUFFER_SECONDS) * 100))
            return f" | HR: Buffering ({pct}%)"

        with lock:
            should_spawn = (not is_computing) and ((now - last_compute_time) >= UPDATE_INTERVAL_SEC)
            if should_spawn:
                is_computing = True
                last_compute_time = now

        if should_spawn:
            sig_snapshot = np.array(channel_means, dtype=np.float64)
            ts_snapshot = np.array(timestamps_ms, dtype=np.float64)
            threading.Thread(
                target=compute_worker,
                args=(sig_snapshot, ts_snapshot, float(fps)),
                daemon=True,
            ).start()

        with lock:
            return f" | HR: {latest_hr:.1f} BPM" if latest_hr is not None else " | HR: Calculating..."

    signal_extraction_main_cheeks(
        input_camera=0,
        input_channel="g",
        show_preview=True,
        frame_callback=on_frame_buffer_update,
    )

    if hr_history:
        print(f"\nSession Average HR: {np.mean(hr_history):.2f} BPM")


if __name__ == "__main__":
    main()