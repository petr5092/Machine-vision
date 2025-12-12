from django.urls import path
from . import views

app_name = 'vision'

urlpatterns = [
    path('', views.media_list, name='media_list'),
    path('upload/', views.media_upload, name='media_upload'),
    path('media/<int:pk>/', views.media_detail, name='media_detail'),


    path('media/<int:pk>/mask/', views.media_mask_page, name='media_mask_page'),
    path('media/<int:id>/preview/<str:mode>/stream/', views.preview_stream_rgb, name='preview_stream'),
    path('media/<int:id>/preview/<str:mode>/image/',  views.preview_image_rgb,  name='preview_image'),

    path('media/<int:media_file_id>/yolo/', views.media_file_yolo, name='media_yolo_page'),
    path('media/<int:id>/yolo/stream/', views.media_file_YOLO_opencv, name='media_yolo_stream'),
    path('media/<int:media_file_id>/yolo_my/', views.media_file_yolo_my, name='media_yolo_page_my'),
    path('media/<int:id>/yolo/stream_my/', views.media_file_YOLO_opencv_my, name='media_yolo_stream_my'),

]
