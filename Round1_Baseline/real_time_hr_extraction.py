import threading
import time
from collections import deque
import traceback 
import numpy as np
import scipy.fft
import scipy.signal

from filters import band_pass_butter_filtering, median_filter, smoothness_priors_detrend
from real_time_channels_cheeks import signal_extraction_main_cheeks


#signal Processing Functions from the pre-recorded video pipeline
def ffourier_transform(signal, fps=30):
    fourier = scipy.fft.fft(signal)
    freq_array = scipy.fft.fftfreq(len(signal), 1.0 / fps)
    return fourier, freq_array


def detect_peaks(signal, time_array):
    indexes, _ = scipy.signal.find_peaks(signal, prominence=0.1)
    timestamp_peaks = [time_array[i] for i in indexes]
    return timestamp_peaks


def filter_plausible_peaks(peaks, min_delta, max_delta):
    mask = (peaks >= min_delta) & (peaks <= max_delta)
    delta_t = peaks[mask]
    return delta_t


def get_hr_bpm(signal, fps=30):
    fourier, freq_array = ffourier_transform(signal, fps)
    valid_mags = np.abs(fourier)
    idx = valid_mags.argmax()
    hr = freq_array[idx]*60
    return hr


def process_15s_buffer(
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
    fc_band = [1, 2]
    order = 3
    filtered = band_pass_butter_filtering(detrended, fps, fc_band, order)

    # heart rate estimation
    if mode == "fft":
        return get_hr_bpm(filtered, fps=fps)

    elif mode == "peak_detection":
        win_time = np.arange(len(filtered), dtype=float) / float(fps)
        timestamp_peaks = detect_peaks(filtered, win_time)
        delta_t = np.diff(timestamp_peaks)
        delta_t = filter_plausible_peaks(delta_t, min_delta=0.4, max_delta=1.50)
        if len(delta_t) == 0:
            return None
        return float(60.0 / np.mean(delta_t))

    return None



#real time buffer manager 
def main():
    BUFFER_SECONDS = 15
    UPDATE_INTERVAL_SEC = 1.0  #recompute HR every 1 second once 15s buffer is full
    ESTIMATION_MODE = "peak_detection"    #choose "fft" or "peak_detection"

    hr_history = deque(maxlen=7)  # for median_filter smoothing across consecutive estimates
    latest_hr = None
    is_computing = False
    last_compute_time = 0.0
    lock = threading.Lock()

    def compute_worker(sig_copy: np.ndarray, ts_copy: np.ndarray, fps: float):
        nonlocal latest_hr, is_computing
        try:
            # Interpolate over isolated 0.0 frames if face was briefly lost
            zero_mask = sig_copy == 0
            if np.all(zero_mask):
                print("[HR Warning] No face detected in buffer.")
                return
            if np.any(zero_mask):
                valid_idx = np.where(~zero_mask)[0]
                sig_copy = np.interp(np.arange(len(sig_copy)), valid_idx, sig_copy[valid_idx])

            hr_val = process_15s_buffer(sig_copy, ts_copy, fps, mode=ESTIMATION_MODE)
            if hr_val is not None and 40.0 <= hr_val <= 200.0:
                hr_history.append(hr_val)

                # Pass a NumPy array (not a list) and odd kernel size to median_filter
                hist_arr = np.array(hr_history, dtype=float)
                if len(hist_arr) >= 3:
                    k = len(hist_arr) if len(hist_arr) % 2 == 1 else len(hist_arr) - 1
                    smoothed_hr = float(median_filter(hist_arr, k)[-1])
                else:
                    smoothed_hr = hr_val

                with lock:
                    latest_hr = smoothed_hr
                print(f"[15s Buffer HR] Raw: {hr_val:.1f} BPM | Smoothed: {smoothed_hr:.1f} BPM")
            else:
                print(f"[HR Warning] Out-of-range or None HR value: {hr_val}")
        except Exception:
            print("[HR Thread Error]:")
            traceback.print_exc()
        finally:
            is_computing = False

    def on_frame_buffer_update(channel_means: deque, timestamps_ms: deque, fps: int) -> str:
        nonlocal is_computing, last_compute_time

        min_required_samples = BUFFER_SECONDS * fps
        current_samples = len(channel_means)

        # Wait until the 15-second buffer is full
        if current_samples < min_required_samples:
            pct = int((current_samples / min_required_samples) * 100)
            return f" | HR: Buffering ({pct}%)"

        now = time.perf_counter()
        if not is_computing and (now - last_compute_time) >= UPDATE_INTERVAL_SEC:
            is_computing = True
            last_compute_time = now

            # Snapshot the 15-second buffer to avoid thread mutation during filtering
            sig_snapshot = np.array(channel_means, dtype=np.float64)
            ts_snapshot = np.array(timestamps_ms, dtype=np.float64)

            threading.Thread(
                target=compute_worker,
                args=(sig_snapshot, ts_snapshot, float(fps)),
                daemon=True,
            ).start()

        with lock:
            if latest_hr is not None:
                return f" | HR: {latest_hr:.1f} BPM"
            return " | HR: Calculating..."

    # run real-time cheek green channel extraction + live HR processing
    green_vector, timestamps, fps = signal_extraction_main_cheeks(
        input_camera=0,
        input_channel="g",
        show_preview=True,
        frame_callback=on_frame_buffer_update,
    )

    if hr_history:
        print(f"\nSession Average HR: {np.mean(hr_history):.2f} BPM")


if __name__ == "__main__":
    main()