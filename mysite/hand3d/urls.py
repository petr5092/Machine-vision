from django.urls import path
from . import views

app_name = 'hand3d'

urlpatterns = [
    path('', views.hands_page, name='hands_page'),
    path('stream/', views.hands_stream, name='hands_stream'),
]
