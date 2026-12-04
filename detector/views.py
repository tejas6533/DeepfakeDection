
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage

from .ml_model import predict_image, generate_heatmap


def home(request):
    return render(request, 'detector/home.html')


def upload(request):

    if request.method == 'POST' and request.FILES.get('media'):

        media = request.FILES['media']

        if not media.content_type or not media.content_type.startswith('image/'):
            return render(request, 'detector/upload.html', {
                'error': 'Please upload an image file.'
            })

        if media.size > 5 * 1024 * 1024:
            return render(request, 'detector/upload.html', {
                'error': 'Image size must be less than 5 MB.'
            })

        fs = FileSystemStorage()

        filename = fs.save(media.name, media)

        file_url = fs.url(filename)
        image_path = fs.path(filename)

        # AI prediction
        prediction, confidence = predict_image(image_path)

        # Generate Grad-CAM heatmap
        heatmap_filename = 'heatmap_' + filename
        heatmap_path = fs.path(heatmap_filename)

        generate_heatmap(image_path, heatmap_path)

        heatmap_url = fs.url(heatmap_filename)

        return render(request, 'detector/result.html', {
            'file_url': file_url,
            'filename': filename,
            'prediction': prediction,
            'confidence': confidence,
            'heatmap_url': heatmap_url
        })

    return render(request, 'detector/upload.html')
