from django import forms
from .models import Media_file

class MediaUploadForm(forms.ModelForm):
    class Meta:
        model = Media_file
        fields = ['description', 'media_file']
        widgets = {
            'description': forms.Textarea(attrs={'class': 'form-control', 'rows': 3, 'placeholder': 'Описание (опционально)'}),
            'media_file': forms.ClearableFileInput(attrs={'class': 'form-control'}),
        }
