import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
canvas = None
prev_point = None
mode_text = "Kau Goreskan Luka Hati"

def count_fingers(hand_landmarks):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    fingers = []
    for tip, pip in zip(tips, pips):
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y else 0)
    return sum(fingers)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # Ujung jari telunjuk untuk efek goresan
            index_tip = hand.landmark[8]
            cx, cy = int(index_tip.x * w), int(index_tip.y * h)

            if prev_point is not None:
                cv2.line(canvas, prev_point, (cx, cy), (0, 0, 255), 5)
            prev_point = (cx, cy)

            # Contoh trigger sederhana berdasarkan jumlah jari terangkat
            raised = count_fingers(hand)
            if raised == 0:
                mode_text = "HUJAN / LUKA HATI"
            elif raised == 2:
                mode_text = "LOVE"
            elif raised >= 4:
                mode_text = "DISKO"
        else:
            prev_point = None

        # Peluruhan halus agar goresan memudar pelan
        canvas = (canvas * 0.94).astype(np.uint8)
        output = cv2.addWeighted(frame, 1.0, canvas, 0.9, 0)

        cv2.putText(
            output, mode_text, (24, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3
        )

        cv2.imshow("Kau Goreskan - Python", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            canvas = np.zeros_like(frame)
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
