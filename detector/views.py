
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage

from .ml_model import predict_image


def home(request):
    return render(request, 'detector/home.html')


def upload(request):

    if request.method == 'POST' and request.FILES.get('media'):

        media = request.FILES['media']

        if not media.content_type or not media.content_type.startswith('image/'):
            return render(request, 'detector/upload.html', {
                'error': 'Please upload an image file.'
            })

        # Limit upload size to 5 MB
        if media.size > 5 * 1024 * 1024:
            return render(request, 'detector/upload.html', {
                'error': 'Image size must be less than 5 MB.'
            })

        fs = FileSystemStorage()

        # Save uploaded image
        filename = fs.save(media.name, media)

        file_url = fs.url(filename)
        image_path = fs.path(filename)

        # AI prediction only (Grad-CAM temporarily disabled)
        prediction, confidence = predict_image(image_path)

        return render(request, 'detector/result.html', {
            'file_url': file_url,
            'filename': filename,
            'prediction': prediction,
            'confidence': confidence
        })

    return render(request, 'detector/upload.html')
