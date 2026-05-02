import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
smooth_x, smooth_y = 0, 0
is_drawing = False
points = []

# Smoothing factor
alpha = 0.3

# Default color
color = (0, 255, 0)

# Window
cv2.namedWindow("Air Writing System", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Air Writing System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ---------- Helper Functions ----------

def is_finger_up(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y

def draw_bezier(canvas, p0, p1, p2, color, thickness=6):
    for t in np.linspace(0, 1, 20):
        x = int((1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0])
        y = int((1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1])
        cv2.circle(canvas, (x, y), thickness // 2, color, -1)

# ---------- Main Loop ----------

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = hand_landmarks.landmark
            h, w, _ = img.shape

            # -------- Gesture Detection --------
            index_up  = is_finger_up(landmarks, 8, 6)
            middle_up = is_finger_up(landmarks, 12, 10)
            ring_up   = is_finger_up(landmarks, 16, 14)
            pinky_up  = is_finger_up(landmarks, 20, 18)

            # -------- STRICT ERASE --------
            if index_up and middle_up and ring_up and pinky_up:
                canvas = np.zeros_like(canvas)
                points = []
                is_drawing = False
                continue

            # -------- DRAW ONLY WITH INDEX --------
            if index_up and not middle_up:

                x = int(landmarks[8].x * w)
                y = int(landmarks[8].y * h)

                # Reset smoothing when starting
                if not is_drawing:
                    smooth_x, smooth_y = x, y
                    points = [(x, y)]
                    is_drawing = True
                    continue

                # Smooth movement
                smooth_x = int(alpha * x + (1 - alpha) * smooth_x)
                smooth_y = int(alpha * y + (1 - alpha) * smooth_y)

                cv2.circle(img, (smooth_x, smooth_y), 6, (0, 255, 0), -1)

                points.append((smooth_x, smooth_y))

                # Draw Bezier curve when enough points
                if len(points) >= 3:
                    p0 = points[-3]
                    p1 = points[-2]
                    p2 = points[-1]

                    # Distance filter (avoid noise)
                    dist = abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])

                    if dist > 3:
                        draw_bezier(canvas, p0, p1, p2, color, 6)

            else:
                is_drawing = False
                points = []

    else:
        is_drawing = False
        points = []

    # -------- Merge Canvas --------
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, img_inv)
    img = cv2.bitwise_or(img, canvas)

    # -------- UI --------
    cv2.putText(img, "R:Red G:Green B:Blue Y:Yellow C:Clear Q:Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    img = cv2.resize(img, (1280, 720))
    cv2.imshow("Air Writing System", img)

    # -------- Controls --------
    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        color = (0, 0, 255)
    elif key == ord('g'):
        color = (0, 255, 0)
    elif key == ord('b'):
        color = (255, 0, 0)
    elif key == ord('y'):
        color = (0, 255, 255)
    elif key == ord('c'):
        canvas = np.zeros_like(canvas)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()