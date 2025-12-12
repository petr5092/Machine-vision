import time
import numpy as np
import cv2
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from ultralytics import YOLO

MODEL = YOLO(getattr(settings, 'WEBCAM_YOLO_WEIGHTS', 'yolov8n.pt'))

def webcam_page(request):
    return render(request, 'webcam/webcam_yolo.html')

@csrf_exempt
def webcam_detect(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)

    conf_thr = float(request.POST.get('conf', '0.4'))
    file = request.FILES.get('frame')
    if not file:
        return JsonResponse({'error': 'no frame'}, status=400)

    data = file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return JsonResponse({'error': 'bad image'}, status=400)

    t0 = time.time()
    res = MODEL.predict(frame, conf=conf_thr, verbose=False)[0]
    names = res.names or MODEL.names or {}

    boxes = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls  = res.boxes.cls.cpu().numpy().astype(int)
        conf = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
            boxes.append({
                'x1': float(x1), 'y1': float(y1), 'x2': float(x2), 'y2': float(y2),
                'cls': int(c), 'label': names.get(int(c), str(int(c))), 'conf': float(p)
            })

    return JsonResponse({'boxes': boxes, 'latency_ms': int((time.time() - t0) * 1000)})
