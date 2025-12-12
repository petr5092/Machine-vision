import cv2
import numpy as np
import time
from django.http import StreamingHttpResponse, HttpResponse
from django.shortcuts import render, get_object_or_404
from opencv.models import Media_file

try:
    import mediapipe as mp
    MP_ERROR = None
except Exception as e:
    mp = None
    MP_ERROR = e

def pose_page(request, media_id: int):
    asset = get_object_or_404(Media_file, id=media_id)
    return render(request, 'mppose/pose_page.html', {'asset': asset})

def pose_stream(request, media_id: int):
    if MP_ERROR is not None:
        return HttpResponse(
            "MediaPipe не установлен: "
            f"{MP_ERROR}\nУстановите: pip install mediapipe opencv-python",
            status=500, content_type='text/plain; charset=utf-8'
        )

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    CONNS   = mp_pose.POSE_CONNECTIONS
    spec_pts = mp_draw.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2)
    spec_con = mp_draw.DrawingSpec(color=(255,255,255), thickness=2, circle_radius=1)

    def gen():
        media = get_object_or_404(Media_file, id=media_id)
        src = media.media_file.path
        cap = cv2.VideoCapture(src)
        is_video = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 1

        pose = mp_pose.Pose(
            static_image_mode=not is_video,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        t0, frames = time.time(), 0

        if not is_video:
            frame = cv2.imread(src)
            if frame is None:
                yield b''; return
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res and res.pose_landmarks:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, CONNS, landmark_drawing_spec=spec_pts, connection_drawing_spec=spec_con)
            ok, buf = cv2.imencode('.jpg', frame)
            if ok:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            pose.close()
            return

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res and res.pose_landmarks:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, CONNS, landmark_drawing_spec=spec_pts, connection_drawing_spec=spec_con)

            fps = frames / max(time.time() - t0, 1e-6)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

            ok, buf = cv2.imencode('.jpg', frame)
            if ok:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

        cap.release()
        pose.close()

    return StreamingHttpResponse(gen(), content_type='multipart/x-mixed-replace; boundary=frame')
