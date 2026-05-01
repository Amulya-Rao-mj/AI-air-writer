import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0

alpha = 0.2  # smoothing factor

# Fullscreen window
cv2.namedWindow("Air Writing System", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Air Writing System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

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

            # Index finger tip
            x = int(hand_landmarks.landmark[8].x * img.shape[1])
            y = int(hand_landmarks.landmark[8].y * img.shape[0])

            # Smooth movement
            smooth_x = int(alpha * x + (1 - alpha) * smooth_x)
            smooth_y = int(alpha * y + (1 - alpha) * smooth_y)

            # Draw pointer
            cv2.circle(img, (smooth_x, smooth_y), 6, (0, 255, 0), -1)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = smooth_x, smooth_y

            # Draw line
            cv2.line(canvas, (prev_x, prev_y), (smooth_x, smooth_y), (0, 255, 0), 3)

            prev_x, prev_y = smooth_x, smooth_y
    else:
        prev_x, prev_y = 0, 0

    # Merge canvas + camera
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, img_inv)
    img = cv2.bitwise_or(img, canvas)

    # Resize for better fullscreen fit
    img = cv2.resize(img, (1280, 720))

    cv2.imshow("Air Writing System", img)

    # FIXED KEY HANDLING
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = np.zeros_like(canvas)  # correct clearing

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()