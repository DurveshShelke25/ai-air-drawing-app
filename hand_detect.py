import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Drawing variables
canvas = None
prev_x, prev_y = 0, 0
draw_color = (255, 0, 255)
mode = "DRAW"


def fingers_up(hand):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    if hand.landmark[tips[0]].x > hand.landmark[tips[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    for i in range(1, 5):
        if hand.landmark[tips[i]].y < hand.landmark[tips[i]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


def generate_frames():
    global canvas, prev_x, prev_y, draw_color, mode

    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)

        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # UI BAR
        cv2.rectangle(frame, (0, 0), (640, 100), (50, 50, 50), -1)

        colors = [(255, 0, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
        for i, col in enumerate(colors):
            cv2.rectangle(frame, (10 + i*70, 10), (70 + i*70, 70), col, -1)

        cv2.rectangle(frame, (320, 10), (400, 70), (200, 200, 200), -1)
        cv2.putText(frame, "ERASE", (325, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

        cv2.putText(frame, f"MODE: {mode}", (450, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                h, w, c = frame.shape

                fingers = fingers_up(hand)

                x = int(hand.landmark[8].x * w)
                y = int(hand.landmark[8].y * h)

                cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)

                # UI Interaction
                if y < 100:
                    prev_x, prev_y = 0, 0

                    if 10 < x < 70:
                        draw_color = (255, 0, 255)
                        mode = "DRAW"
                    elif 80 < x < 140:
                        draw_color = (255, 0, 0)
                        mode = "DRAW"
                    elif 150 < x < 210:
                        draw_color = (0, 255, 0)
                        mode = "DRAW"
                    elif 220 < x < 280:
                        draw_color = (0, 0, 255)
                        mode = "DRAW"
                    elif 320 < x < 400:
                        mode = "ERASE"

                # Drawing
                elif fingers[1] == 1 and fingers[2] == 0:
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y

                    if mode == "DRAW":
                        cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, 5)
                    else:
                        cv2.circle(canvas, (x, y), 30, (0, 0, 0), -1)

                    prev_x, prev_y = x, y
                else:
                    prev_x, prev_y = 0, 0

                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        else:
            prev_x, prev_y = 0, 0

        frame = cv2.add(frame, canvas)

        # Convert to stream
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')