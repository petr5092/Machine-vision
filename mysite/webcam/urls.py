from django.urls import path
from . import views

app_name = 'webcam'

urlpatterns = [
    path('', views.webcam_page, name='page'),
    path('detect/', views.webcam_detect, name='detect'),
]
