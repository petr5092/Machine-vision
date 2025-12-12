from django.urls import path
from . import views

app_name = 'mppose'

urlpatterns = [
    path('pose/<int:media_id>/', views.pose_page, name='pose_page'),
    path('pose/<int:media_id>/stream/', views.pose_stream, name='pose_stream'),
]
