import time
import cv2
import numpy as np
from django.http import StreamingHttpResponse, HttpResponse
from django.shortcuts import render

try:
    import mediapipe as mp
    MP_ERROR = None
except Exception as e:
    mp = None
    MP_ERROR = e


def hands_page(request):
    return render(request, 'hand3d/hands3d.html')


def hands_stream(request):
    if MP_ERROR is not None:
        return HttpResponse(
            "MediaPipe не установлен: "
            f"{MP_ERROR}\nУстановите: pip install mediapipe opencv-python",
            status=500, content_type='text/plain; charset=utf-8'
        )

    cam_index = int(request.GET.get('cam', '0'))        # номер веб-камеры (по умолчанию 0)
    mirror    = request.GET.get('mirror', '1') == '1'   # отзеркалить как в селфи
    width     = int(request.GET.get('w', '0'))          # желаемая ширина (0 — не задавать)
    height    = int(request.GET.get('h', '0'))          # желаемая высота (0 — не задавать)

    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils
    spec_pts = mp_draw.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2)
    spec_con = mp_draw.DrawingSpec(color=(255,255,255), thickness=2, circle_radius=1)

    def gen():
        cap = cv2.VideoCapture(cam_index)
        if width > 0:  cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        if height > 0: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not cap.isOpened():
            yield b''; return

        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        t0, frames = time.time(), 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1

            if mirror:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            if res.multi_hand_landmarks:
                for lm in res.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame, lm, mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=spec_pts,
                        connection_drawing_spec=spec_con
                    )

            fps = frames / max(time.time() - t0, 1e-6)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

            ok, buf = cv2.imencode('.jpg', frame)
            if not ok:
                continue
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

        cap.release()
        hands.close()

    return StreamingHttpResponse(gen(), content_type='multipart/x-mixed-replace; boundary=frame')
