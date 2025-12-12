import cv2, time, numpy as np
from django.http import StreamingHttpResponse, HttpResponse
from django.shortcuts import render, get_object_or_404
from django.core.paginator import Paginator
from django.urls import reverse
from .models import Media_file
from .forms import MediaUploadForm
from ultralytics import YOLO
from .models import Media_file

def media_list(request):
    qs = Media_file.objects.all().order_by('-id')
    assets = Paginator(qs, 12).get_page(request.GET.get('page'))
    return render(request, 'opencv/media_list.html', {'assets': assets})

def media_detail(request, pk: int):
    asset = get_object_or_404(Media_file, pk=pk)
    return render(request, 'opencv/media_detail.html', {'asset': asset})

def media_upload(request):
    if request.method == 'POST':
        form = MediaUploadForm(request.POST, request.FILES)
        if form.is_valid():
            asset = form.save()
            return redirect(reverse('vision:media_detail', args=[asset.pk]))
    else:
        form = MediaUploadForm()
    return render(request, 'opencv/media_upload.html', {'form': form})

# --- страница с ползунками ---
def media_mask_page(request, pk: int):
    asset = get_object_or_404(Media_file, pk=pk)
    ctx = dict(
        asset=asset,
        r1=int(request.GET.get('r1', 0)),
        g1=int(request.GET.get('g1', 0)),
        b1=int(request.GET.get('b1', 0)),
        r2=int(request.GET.get('r2', 255)),
        g2=int(request.GET.get('g2', 255)),
        b2=int(request.GET.get('b2', 255)),
        min_area=int(request.GET.get('min_area', 400)),
    )
    return render(request, 'opencv/media_mask.html', ctx)

# --- общая функция применения RGB-порогов ---
def _apply_rgb(frame_bgr, r1,g1,b1, r2,g2,b2, mode='mask', min_area=400):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    lower = np.array([r1, g1, b1], dtype=np.uint8)
    upper = np.array([r2, g2, b2], dtype=np.uint8)
    mask  = cv2.inRange(rgb, lower, upper)

    if mode == 'mask':
        # вне диапазона — чёрные пиксели
        return cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask)

    # mode == 'bbox': рисуем красные рамки по связным областям маски
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if w*h >= int(min_area):
            cv2.rectangle(frame_bgr, (x,y), (x+w,y+h), (0,0,255), 2)
    return frame_bgr

# --- единый стрим (для ВИДЕО) ---
def preview_stream_rgb(request, id, mode):
    r1 = int(request.GET.get('r1', 0));   g1 = int(request.GET.get('g1', 0));   b1 = int(request.GET.get('b1', 0))
    r2 = int(request.GET.get('r2', 255)); g2 = int(request.GET.get('g2', 255)); b2 = int(request.GET.get('b2', 255))
    min_area = int(request.GET.get('min_area', 400))

    def gen():
        obj = get_object_or_404(Media_file, id=id)
        cap = cv2.VideoCapture(obj.media_file.path)
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                out = _apply_rgb(frame, r1,g1,b1, r2,g2,b2, mode=mode, min_area=min_area)
                ok, buf = cv2.imencode('.jpg', out)
                if not ok: continue
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                time.sleep(0.033)
        finally:
            cap.release()
    return StreamingHttpResponse(gen(), content_type='multipart/x-mixed-replace; boundary=frame')

# --- разовый ответ (для ИЗОБРАЖЕНИЙ) ---
def preview_image_rgb(request, id, mode):
    r1 = int(request.GET.get('r1', 0));   g1 = int(request.GET.get('g1', 0));   b1 = int(request.GET.get('b1', 0))
    r2 = int(request.GET.get('r2', 255)); g2 = int(request.GET.get('g2', 255)); b2 = int(request.GET.get('b2', 255))
    min_area = int(request.GET.get('min_area', 400))

    obj = get_object_or_404(Media_file, id=id)
    frame = cv2.imread(obj.media_file.path)
    if frame is None: return HttpResponse(status=404)

    out = _apply_rgb(frame, r1,g1,b1, r2,g2,b2, mode=mode, min_area=min_area)
    ok, buf = cv2.imencode('.jpg', out)
    if not ok: return HttpResponse(status=500)
    return HttpResponse(buf.tobytes(), content_type='image/jpeg')


def media_file_yolo(request, media_file_id):
    media_file = get_object_or_404(Media_file, id=media_file_id)
    return render(request, 'opencv/media_yolo.html', {
        'media_file': media_file,
     })

def media_file_YOLO_opencv(request, id):
    def stream_YOLO(media_file_id):
        media_file = get_object_or_404(Media_file, id=media_file_id)
        media_file_path = media_file.media_file.path
        cap = cv2.VideoCapture(media_file_path)
        model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # Предсказание модели для каждого кадра
            results = model.predict(frame)
            # Получение кадра с наложенными результатами
            frame_with_results = results[0].plot()
            # Показать кадр
            ret, jpeg = cv2.imencode('.jpg', frame_with_results)
            yield (b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        # Destroy all the windows
    return StreamingHttpResponse(stream_YOLO(id), content_type='multipart/x-mixed-replace; boundary=frame')



def media_file_yolo_my(request, media_file_id):
    media_file = get_object_or_404(Media_file, id=media_file_id)
    return render(request, 'opencv/media_yolo.html', {
        'media_file': media_file,
     })

def media_file_YOLO_opencv_my(request, id):
    def stream_YOLO_my(media_file_id):
        media_file = get_object_or_404(Media_file, id=media_file_id)
        media_file_path = media_file.media_file.path
        cap = cv2.VideoCapture(media_file_path)
        model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # Предсказание модели для каждого кадра
            results = model.predict(frame)
            # Получение кадра с наложенными результатами
            frame_with_results = results[0].plot()
            # Показать кадр
            ret, jpeg = cv2.imencode('.jpg', frame_with_results)
            yield (b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        # Destroy all the windows
    return StreamingHttpResponse(stream_YOLO_my(id), content_type='multipart/x-mixed-replace; boundary=frame')



