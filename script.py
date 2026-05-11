"""
=============================================================
    HAND GESTURE MOUSE CONTROLLER
=============================================================
    Control the mouse using hand gestures only

    DEPENDENCIES:
        pip install opencv-python mediapipe pyautogui numpy

    SUPPORTED GESTURES:
        Index up     -> Left click
        Index+Middle -> Double click
        Pinch        -> Right click
        Closed fist  -> Hold (drag)
        Open hand    -> Release

    LEFT HAND  -> Cursor movement
    RIGHT HAND -> Actions (clicks)

    QUIT: Press 'Q'
=============================================================
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math
from threading import Thread
from queue import Queue

# ─── Configuration ──────────────────────────────────────────

SMOOTHING        = 0.25
HAND_DEADZONE    = 15
GESTURE_COOLDOWN = 0.6
SHOW_DEBUG       = True
PROCESS_EVERY_N  = 2

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0

SCREEN_W, SCREEN_H = pyautogui.size()
CAM_W, CAM_H       = 640, 360

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# ─── State ───────────────────────────────────────────────────

cursor_x, cursor_y = SCREEN_W // 2, SCREEN_H // 2
last_gesture_time  = 0
is_dragging        = False

# ─── Utils ──────────────────────────────────────────────────

def fingers_up(hand_landmarks):
    tips   = [4, 8, 12, 16, 20]
    joints = [3, 6, 10, 14, 18]
    lm = hand_landmarks.landmark

    fingers = []
    fingers.append(lm[tips[0]].x < lm[joints[0]].x)

    for i in range(1, 5):
        fingers.append(lm[tips[i]].y < lm[joints[i]].y)

    return tuple(fingers)

def finger_distance(hand_landmarks, tip1, tip2, img_w, img_h):
    lm = hand_landmarks.landmark
    x1, y1 = lm[tip1].x * img_w, lm[tip1].y * img_h
    x2, y2 = lm[tip2].x * img_w, lm[tip2].y * img_h
    return math.hypot(x2 - x1, y2 - y1)

def identify_gesture(hand_landmarks, img_w, img_h):
    f = fingers_up(hand_landmarks)
    thumb, index, middle, ring, pinky = f

    pinch_dist = finger_distance(hand_landmarks, 4, 8, img_w, img_h)

    if not any([index, middle, ring, pinky]):
        return "DRAG"

    if all([index, middle, ring, pinky]):
        return "RELEASE"

    if pinch_dist < 35:
        return "RIGHT_CLICK"

    if index and not middle and not ring and not pinky:
        return "LEFT_CLICK"

    if index and middle and not ring and not pinky:
        return "DOUBLE_CLICK"

    return "NONE"

def draw_info(frame, gesture, dragging):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    cv2.rectangle(overlay, (8, 8), (280, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    color = (0, 255, 120) if gesture != "NONE" else (180, 180, 180)
    cv2.putText(frame, f"Gesture: {gesture}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    drag_col = (0, 200, 255) if dragging else (150, 150, 150)
    cv2.putText(frame, f"Drag: {'ACTIVE' if dragging else 'OFF'}", (16, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, drag_col, 2)

# ─── Main ───────────────────────────────────────────────────

def main():
    global cursor_x, cursor_y, last_gesture_time, is_dragging

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    frame_q = Queue(maxsize=2)
    stop_flag = False

    def capture_loop():
        while not stop_flag:
            ret, f = cap.read()
            if not ret:
                continue
            f = cv2.flip(f, 1)

            if frame_q.full():
                frame_q.get()
            frame_q.put(f)

    Thread(target=capture_loop, daemon=True).start()

    while True:
        frame = frame_q.get()
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        gesture = "NONE"
        hand_result = hands.process(rgb)

        if hand_result.multi_hand_landmarks:
            for hand_lm, hh in zip(hand_result.multi_hand_landmarks,
                                   hand_result.multi_handedness):

                label = hh.classification[0].label
                mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

                if label == 'Left':
                    lm = hand_lm.landmark[8]
                    target_x = SCREEN_W * lm.x
                    target_y = SCREEN_H * lm.y

                    dist = math.hypot(target_x - cursor_x, target_y - cursor_y)

                    if dist > HAND_DEADZONE:
                        cursor_x += SMOOTHING * (target_x - cursor_x)
                        cursor_y += SMOOTHING * (target_y - cursor_y)
                        pyautogui.moveTo(int(cursor_x), int(cursor_y))

                elif label == 'Right':
                    gesture = identify_gesture(hand_lm, w, h)
                    now = time.time()

                    if now - last_gesture_time > GESTURE_COOLDOWN:
                        if gesture == "LEFT_CLICK":
                            pyautogui.click()

                        elif gesture == "DOUBLE_CLICK":
                            pyautogui.doubleClick()

                        elif gesture == "RIGHT_CLICK":
                            pyautogui.rightClick()

                        elif gesture == "DRAG" and not is_dragging:
                            pyautogui.mouseDown()
                            is_dragging = True

                        elif gesture == "RELEASE" and is_dragging:
                            pyautogui.mouseUp()
                            is_dragging = False

                        last_gesture_time = now

        else:
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False

        if SHOW_DEBUG:
            draw_info(frame, gesture, is_dragging)

        cv2.imshow("Hand Gesture Mouse [Q to quit]", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()