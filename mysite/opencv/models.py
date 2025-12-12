from django.db import models

class Media_file(models.Model):
    media_file = models.FileField('Медиа файл объекта',upload_to='media_file/')
    description = models.TextField('Описание изображения',blank=True)

# Create your models here.


