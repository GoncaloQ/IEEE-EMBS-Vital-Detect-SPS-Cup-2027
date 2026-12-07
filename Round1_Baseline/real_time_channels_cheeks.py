'''
input live camera feed (or video source) and choose the rgb channel you want to extract
output is the real-time mean of each frame of the chosen rgb channel after masking only the cheeks of the person
'''
import os
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if __package__:
    from .utils import download_model_if_missing
else:
    from utils import download_model_if_missing

    #upper cheek landmarks
LEFT_UPPER_CHEEK = [117, 118, 101, 36, 205, 207, 187, 147, 123]
RIGHT_UPPER_CHEEK = [346, 347, 330, 266, 425, 427, 411, 376, 352]

def create_face_landmarker(model_path: str, running_mode, result_callback=None):
    """Initializes MediaPipe FaceLandmarker with GPU fallback to CPU."""
    # uses GPU if available
    for delegate in (python.BaseOptions.Delegate.GPU, python.BaseOptions.Delegate.CPU):
        try:
            base_options = python.BaseOptions(model_asset_path=model_path, delegate=delegate)
            #detector with minimal options (faster)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                result_callback=result_callback,
            )
            return vision.FaceLandmarker.create_from_options(options)
        except Exception:
            continue
    raise RuntimeError("Failed to initialize MediaPipe FaceLandmarker.")

#converts the normalized coordinates to frame width
def get_raw_pts(landmarks, landmark_indices, width:int, height:int) -> np.ndarray:
    return np.array(
        [[landmarks[idx].x * width, landmarks[idx].y * height] for idx in landmark_indices],
        dtype=np.float32,
    )

#smooths the cheek tracking adaptatively according to the velocity of face movements
def adaptive_smooth(raw_pts, prev_pts, face_width):
    if prev_pts is None:
        return raw_pts
    mean_shift = np.mean(np.linalg.norm(raw_pts - prev_pts, axis=1))
    norm_speed = mean_shift / max(face_width, 1.0)
    alpha = np.clip(0.25 + norm_speed * 18.0, 0.25, 0.95)
    return (alpha * raw_pts) + ((1.0 - alpha) * prev_pts)


def extract_cheek_roi(frame, pts_int, channel_idx:int, width:int, height: int, min_pixels=80):
    #bounding box of each cheek
    x, y, w, h = cv2.boundingRect(pts_int)
    x, y = max(0, x), max(0, y)
    w, h = min(width - x, w), min(height - y, h)
    if w <= 0 or h <= 0:
        return 0.0, 0

    #build convex hull in local ROI coordinates and fill mask with 255
    local_hull = cv2.convexHull(pts_int - [x, y])
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [local_hull], 255)        

    pixel_count = cv2.countNonZero(roi_mask)
    #in case the cheek is occluded
    if pixel_count < min_pixels:
        return 0.0, 0

    #calculate mean within the chosen channel ROI
    channel_roi = frame[y : y + h, x : x + w, channel_idx]
    c_mean = cv2.mean(channel_roi, mask=roi_mask)[0]
    return float(c_mean * pixel_count), int(pixel_count)


def compute_cheeks_channel_mean(
    frame: np.ndarray,
    landmarks,
    prev_left_pts: np.ndarray | None,
    prev_right_pts: np.ndarray | None,
    channel_idx: int,
    width: int,
    height: int,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Updates smoothed cheek polygons and returns combined mean intensity for the frame."""
    if landmarks is None:
        return 0.0, None, None

    raw_left_pts = get_raw_pts(landmarks, LEFT_UPPER_CHEEK, width, height)
    raw_right_pts = get_raw_pts(landmarks, RIGHT_UPPER_CHEEK, width, height)

    face_width = float(np.linalg.norm(raw_right_pts[0] - raw_left_pts[0]))

    smooth_left_pts = adaptive_smooth(raw_left_pts, prev_left_pts, face_width)
    smooth_right_pts = adaptive_smooth(raw_right_pts, prev_right_pts, face_width)

    left_sum, left_px = extract_cheek_roi(
        frame, smooth_left_pts.astype(np.int32), channel_idx, width, height
    )
    right_sum, right_px = extract_cheek_roi(
        frame, smooth_right_pts.astype(np.int32), channel_idx, width, height
    )

    total_px = left_px + right_px
    c_mean = (left_sum + right_sum) / total_px if total_px > 0 else 0.0
    return c_mean, smooth_left_pts, smooth_right_pts


#only saves the last 15 seconds of information (sliding window)
def extract_upper_cheeks_rgb(
    camera_index: int | str = 0,
    model_path: str = "face_landmarker.task",
    target_channel: str = "g",
    buffer_seconds: int = 10,
    show_preview: bool = True,
    frame_callback=None,
    override_fps: float | None = None,
    log_stats: bool = True,
):
    """
    Tracks upper cheek masks (left + right) in real time using LIVE_STREAM mode
    and calculates average R, G, or B channel values for each frame across the
    combined cheek regions using fast per-cheek ROI cropping.

    Returns: channel_means (1D numpy array), timestamps_ms (1D numpy array), fps (float)
    """
    channel_map = {"b": 0, "g": 1, "r": 2}
    channel_idx = channel_map[target_channel]
    is_video_file = isinstance(camera_index, (str, os.PathLike) )  
    if is_video_file:
        camera_index = os.fspath(camera_index)
        
    # LIVE_STREAM mode for 1 face
    download_model_if_missing(model_path)

    latest_landmarks = None
    landmarks_lock = threading.Lock()
    dispatch_times = {}
    inference_latencies_ms = []

    def on_detection_result(result, output_image, timestamp_ms: int):
        #updates the landmarks
        nonlocal latest_landmarks

        #calculates the processing time
        t_dispatch = dispatch_times.pop(timestamp_ms, None)
        if t_dispatch is not None:
            inference_latencies_ms.append((time.perf_counter() - t_dispatch) * 1000.0)

        with landmarks_lock:
            latest_landmarks = result.face_landmarks[0] if result.face_landmarks else None

    running_mode = vision.RunningMode.VIDEO if is_video_file else vision.RunningMode.LIVE_STREAM
    detector = create_face_landmarker(
        model_path,
        running_mode=running_mode,
        result_callback=None if is_video_file else on_detection_result,
    )    

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return None, None, None

    # requests to change frame width, height and fame rate of the live web cam so it is faster
    if not is_video_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

    detected_fps = cap.get(cv2.CAP_PROP_FPS)
    if override_fps is not None:
        fps = float(override_fps)
    elif detected_fps and detected_fps > 0:
        fps = float(detected_fps) if is_video_file else int(detected_fps)
    else:
        fps = 30.0 if is_video_file else 30

    #get information about the camera feed; sometimes the camera doesn't support the requested settings
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    #buffers for velocity-adaptive temporal smoothing of cheek cordinates
    prev_left_pts = None
    prev_right_pts = None

    #output rolling buffers and timing trackers
    max_samples = None if (is_video_file or buffer_seconds is None) else int(round(buffer_seconds * fps))
    channel_means = deque(maxlen=max_samples)
    timestamps_ms = deque(maxlen=max_samples)
    frame_proc_times_ms = []

    last_ts_ms = -1
    frame_idx = 0
    fps_timer = time.perf_counter()
    fps_counter = 0
    live_fps = 0.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            #start counter (to calculate processing time)
            t_proc_start = time.perf_counter()

            if is_video_file:
                now_ms = int(round((frame_idx / fps) * 1000.0))
            else:
                # checks increasing millisecond timestamp for LIVE_STREAM
                now_ms = int(t_proc_start * 1000)
                if now_ms <= last_ts_ms:
                    now_ms = last_ts_ms + 1
                last_ts_ms = now_ms

            #downscale to 320x240 for fast asynchronous inference
            small_frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_LINEAR)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)

            if is_video_file:
                result = detector.detect_for_video(mp_image, now_ms)
                landmarks = result.face_landmarks[0] if result.face_landmarks else None
            else:
                dispatch_times[now_ms] = time.perf_counter()
                detector.detect_async(mp_image, now_ms)
                with landmarks_lock:
                    landmarks = latest_landmarks

            c_mean, prev_left_pts, prev_right_pts = compute_cheeks_channel_mean(frame, landmarks, prev_left_pts, prev_right_pts, channel_idx, width, height)

            # clculate frame latency
            proc_ms = (time.perf_counter() - t_proc_start) * 1000.0
            frame_proc_times_ms.append(proc_ms)

            channel_means.append(c_mean)
            timestamps_ms.append(now_ms)
            hud_extra = ""
            if frame_callback is not None:
                hud_extra = frame_callback(channel_means, timestamps_ms, fps) or ""

            #preview of processing time
            if show_preview:
                fps_counter += 1
                if time.perf_counter() - fps_timer >= 1.0:
                    live_fps = fps_counter / (time.perf_counter() - fps_timer)
                    fps_counter = 0
                    fps_timer = time.perf_counter()

                max_ms = max(frame_proc_times_ms)

                #print this in live recording
                cv2.putText(
                    frame,
                    f"FPS: {live_fps:.1f} | {target_channel.upper()}: {c_mean:.2f} | "
                    f"Proc: {proc_ms:.2f} ms (Max: {max_ms:.2f} ms){hud_extra}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                #if user presses q live recording is stopped
                cv2.imshow("Real-Time Cheek Extraction (Press Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1   
    finally:
        cap.release()
        if show_preview:
            cv2.destroyAllWindows()
        detector.close()

    #prints the maximum processing time and steady max processing time
    if log_stats and frame_proc_times_ms:
        proc_arr = np.array(frame_proc_times_ms)
        steady_arr = proc_arr[1:] if len(proc_arr) > 1 else proc_arr
        print(f"Extraction complete! Extracted {len(channel_means)} frame measurements.")
        print(f"Max processing time per frame (overall) : {np.max(proc_arr):.2f} ms")
        print(f"Max processing time per frame (steady)  : {np.max(steady_arr):.2f} ms")
        print(f"Avg processing time per frame           : {np.mean(steady_arr):.2f} ms")
        if inference_latencies_ms:
            print(f"Max async MediaPipe inference latency   : {np.max(inference_latencies_ms):.2f} ms")

    return np.array(channel_means), np.array(timestamps_ms), fps


def signal_extraction_main_cheeks(input_camera=0, input_channel="g", show_preview=True, frame_callback=None, override_fps = None, log_stats = True):
    """
    input_camera is the webcam index (default 0)
    input_channel is either:
    'r' for red channel, 'g' for green channel or 'b' for blue channel
    """
    if input_channel not in ("r", "g", "b"):
        print("invalid input channel")
        return None

    #run real time signal extraction
    return extract_upper_cheeks_rgb(
        camera_index=input_camera,
        target_channel=input_channel,
        show_preview=show_preview,
        frame_callback=frame_callback,
        override_fps=override_fps,
        log_stats=log_stats
    )


if __name__ == "__main__":
    green_vector, timestamps, fps = signal_extraction_main_cheeks(
        input_camera=0, input_channel="g", show_preview=True
    )