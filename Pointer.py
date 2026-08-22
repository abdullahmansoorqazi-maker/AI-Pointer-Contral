import cv2
import pyautogui
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Performance Settings
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

# 2. Setup MediaPipe Detector
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)

# 3. Camera Setup
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

screen_width, screen_height = pyautogui.size()

# Cursor Smoothness & Deadzone Parameters
prev_x, prev_y = 0, 0
smooth_factor = 0.25  # 0.20 to 0.35 gives smooth yet responsive tracking
deadzone = 3          # Ignore micro jitter under 3 pixels

# Timers
last_click_time = 0
last_scroll_time = 0
last_zoom_time = 0

prev_hand_y = None
prev_hand_scale = None

# Distance helper normalized by hand size
def get_norm_dist(p1, p2, hand_scale):
    dist_px = np.hypot(p1.x - p2.x, p1.y - p2.y)
    return dist_px / hand_scale if hand_scale > 0 else dist_px

print("⚡ Debug & Ultra-Smooth AI Pointer Running! Press 'q' to exit.")
start_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    frame_timestamp_ms = int((time.time() - start_time) * 1000)
    detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

    current_time = time.time()

    if detection_result.hand_landmarks:
        landmarks = detection_result.hand_landmarks[0]

        # Key Landmarks
        p_wrist = landmarks[0]
        p_thumb = landmarks[4]
        p_index = landmarks[8]
        p_middle = landmarks[12]
        p_ring = landmarks[16]
        p_pinky = landmarks[20]
        p_mcp = landmarks[9]

        # Scale factor (wrist to middle MCP) to handle camera distance
        hand_scale = np.hypot(p_wrist.x - p_mcp.x, p_wrist.y - p_mcp.y)

        # Normalized Distances (100% camera distance independent)
        dist_thumb_index = get_norm_dist(p_thumb, p_index, hand_scale)
        dist_thumb_middle = get_norm_dist(p_thumb, p_middle, hand_scale)

        # Finger Open States
        is_index_open = p_index.y < landmarks[6].y
        is_middle_open = p_middle.y < landmarks[10].y
        is_ring_open = p_ring.y < landmarks[14].y
        is_pinky_open = p_pinky.y < landmarks[18].y

        # Pixel Coordinates for visualization
        ix, iy = int(p_index.x * w), int(p_index.y * h)
        tx, ty = int(p_thumb.x * w), int(p_thumb.y * h)
        mx, my = int(p_middle.x * w), int(p_middle.y * h)

        # -------------------------------------------------------------
        # 1. ZOOM GESTURE (🖐️ OPEN PALM)
        # -------------------------------------------------------------
        if is_index_open and is_middle_open and is_ring_open and is_pinky_open:
            cv2.putText(frame, "MODE: ZOOM (Move Near/Far)", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            if prev_hand_scale is not None and (current_time - last_zoom_time > 0.4):
                scale_change = hand_scale - prev_hand_scale

                if scale_change > 0.035:  # Moving closer
                    pyautogui.hotkey('ctrl', '+')
                    last_zoom_time = current_time
                    cv2.putText(frame, ">> ZOOM IN <<", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                elif scale_change < -0.035:  # Moving away
                    pyautogui.hotkey('ctrl', '-')
                    last_zoom_time = current_time
                    cv2.putText(frame, ">> ZOOM OUT <<", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            prev_hand_scale = hand_scale
            prev_hand_y = None

        # -------------------------------------------------------------
        # 2. SCROLL GESTURE (✌️ VICTORY SIGN)
        # -------------------------------------------------------------
        elif is_index_open and is_middle_open and not is_ring_open and not is_pinky_open:
            cv2.putText(frame, "MODE: SCROLL (Move Up/Down)", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 165, 0), 2)

            curr_hand_y = p_mcp.y
            if prev_hand_y is not None and (current_time - last_scroll_time > 0.12):
                y_delta = prev_hand_y - curr_hand_y

                if y_delta > 0.03:  # Moving Up
                    pyautogui.scroll(160)
                    last_scroll_time = current_time
                    cv2.putText(frame, "SCROLL UP", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                elif y_delta < -0.03:  # Moving Down
                    pyautogui.scroll(-160)
                    last_scroll_time = current_time
                    cv2.putText(frame, "SCROLL DOWN", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            prev_hand_y = curr_hand_y
            prev_hand_scale = None

        else:
            prev_hand_y = None
            prev_hand_scale = None

            # Live Debug Info on Screen
            cv2.putText(frame, f"Thumb-Index Dist: {dist_thumb_index:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            # -------------------------------------------------------------
            # 3. LEFT CLICK (PINCH THUMB + INDEX)
            # Threshold: Normalized dist < 0.35
            # -------------------------------------------------------------
            if dist_thumb_index < 0.35:
                cv2.line(frame, (ix, iy), (tx, ty), (0, 255, 0), 3)  # Green line on pinch
                cv2.putText(frame, "LEFT CLICK!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

                if current_time - last_click_time > 0.3:
                    pyautogui.click(button='left')
                    last_click_time = current_time

            # -------------------------------------------------------------
            # 4. RIGHT CLICK (PINCH THUMB + MIDDLE)
            # Threshold: Normalized dist < 0.35
            # -------------------------------------------------------------
            elif dist_thumb_middle < 0.35:
                cv2.line(frame, (mx, my), (tx, ty), (0, 0, 255), 3)  # Red line on pinch
                cv2.putText(frame, "RIGHT CLICK!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

                if current_time - last_click_time > 0.3:
                    pyautogui.click(button='right')
                    last_click_time = current_time

            # -------------------------------------------------------------
            # 5. CURSOR MOVEMENT (INDEX OPEN)
            # -------------------------------------------------------------
            elif is_index_open:
                cv2.circle(frame, (ix, iy), 8, (255, 255, 0), cv2.FILLED)

                margin = 70
                mapped_x = np.interp(ix, (margin, w - margin), (0, screen_width))
                mapped_y = np.interp(iy, (margin, h - margin), (0, screen_height))

                # Exponential Smoothing with Micro-Jitter Deadzone Filter
                dx = mapped_x - prev_x
                dy = mapped_y - prev_y

                if abs(dx) > deadzone or abs(dy) > deadzone:
                    curr_x = prev_x + dx * smooth_factor
                    curr_y = prev_y + dy * smooth_factor
                else:
                    curr_x, curr_y = prev_x, prev_y

                pyautogui.moveTo(int(curr_x), int(curr_y))
                prev_x, prev_y = curr_x, curr_y

    cv2.imshow('AI Pointer Debug Window', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()