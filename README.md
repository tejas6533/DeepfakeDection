# DeepFakeDetect

An AI-powered deepfake image detection web application built with Django and PyTorch. It classifies uploaded images as **Fake** or **Real**, displays a confidence score, and generates a Grad-CAM heatmap to highlight regions that influenced the prediction.

## Live Demo

https://deepfakedection.onrender.com/

## Features

- EfficientNet-B0 image classification
- Fake/Real prediction with confidence score
- Grad-CAM visual explanation
- Django upload and results interface
- SQLite database for local development
- Render-ready build and static-file configuration

## How It Works

1. A user uploads an image through the Django web interface.
2. The image is resized to 224 × 224 pixels and normalized.
3. `deepfake_model.pth` is loaded into an EfficientNet-B0 model.
4. The model predicts either `Fake` or `Real` and calculates its confidence.
5. Grad-CAM analyzes the final convolutional feature layer and produces a heatmap.
6. The original image and heatmap are shown in the results page.

## Tech Stack

- **Backend:** Python, Django
- **Machine learning:** PyTorch, torchvision
- **Model:** EfficientNet-B0
- **Image processing:** Pillow, OpenCV, NumPy
- **Frontend:** HTML, Bootstrap 5
- **Database:** SQLite
- **Static files:** WhiteNoise
- **Deployment:** Gunicorn / Render

## Project Structure

```text
DeepfakeDection/
├── config/                  # Django project settings and URL configuration
├── detector/                # Detection app
│   ├── ml_model.py          # EfficientNet-B0 loading, prediction, and Grad-CAM
│   ├── views.py             # Upload and result request handling
│   ├── urls.py              # App routes
│   └── templates/detector/  # Home, upload, and result HTML templates
├── deepfake_model.pth       # Trained model weights
├── train_model.py           # EfficientNet-B0 training script
├── build.sh                 # Deployment build script
├── manage.py                # Django management utility
└── requirements.txt         # Python dependencies
```

## Requirements

- Python 3.10 or newer
- pip
- A virtual environment is recommended

Use Python 3.11 or 3.12 if a dependency does not yet provide a compatible wheel for your Python version.

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/tejas6533/DeepfakeDection.git
cd DeepfakeDection
```

### 2. Create and activate a virtual environment

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Apply database migrations

```bash
python manage.py migrate
```

### 5. Start the development server

```bash
python manage.py runserver
```

Open http://127.0.0.1:8000/ in a browser. The upload page is available at http://127.0.0.1:8000/upload/.

## Environment Variables

The application reads the following optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | Development key | Django secret key; set a strong unique value in production |
| `DEBUG` | `True` | Set to `False` in production |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost` | Comma-separated host names |

Example:

```bash
export SECRET_KEY="replace-with-a-long-random-secret"
export DEBUG="False"
export ALLOWED_HOSTS="your-domain.example"
```

On Windows PowerShell:

```powershell
$env:SECRET_KEY="replace-with-a-long-random-secret"
$env:DEBUG="False"
$env:ALLOWED_HOSTS="your-domain.example"
```

## Training the Model

`train_model.py` expects an ImageFolder-style dataset:

```text
dataset/
├── train/
│   ├── Fake/
│   └── Real/
└── validation/
    ├── Fake/
    └── Real/
```

After preparing the directories, run:

```bash
python train_model.py
```

The script:

- Uses GPU acceleration automatically when CUDA is available
- Resizes and normalizes images to 224 × 224
- Trains EfficientNet-B0 for 5 epochs
- Saves weights to `deepfake_model.pth`

Training parameters are currently hardcoded, including a batch size of 16 and a learning rate of `0.0001`. The dataset is not included in this repository.

## Deployment

The included `build.sh` installs dependencies, collects static files, and applies migrations:

```bash
./build.sh
```

A typical production process is:

```bash
gunicorn config.wsgi:application
```

Before deploying publicly, set `SECRET_KEY`, `DEBUG=False`, and `ALLOWED_HOSTS` appropriately.

## Limitations

- Predictions are not forensic guarantees and should not be treated as definitive proof.
- The repository does not include the original training dataset.
- Model behavior depends heavily on the quality and diversity of its training data.
- Upload behavior is currently designed for image files; the UI does not provide video analysis.

## Contributing

Contributions are welcome. Please:

1. Fork the repository.
2. Create a feature branch.
3. Keep changes focused and documented.
4. Run the Django checks before submitting:

```bash
python manage.py check
python manage.py migrate
```

## License

No license is currently specified in this repository. All rights remain with the repository owner until a license is added.


<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/e727b17e-a612-40ea-bdcd-5fd5200564ff" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/015ff924-8a8a-4412-ba6a-3ec470816f35" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/6f6ccd2a-4614-4c73-a0f1-950a5ddcdf53" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/2c73f226-d9c1-495d-93cc-ecef4ef92fa0" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/a9f675b3-2055-493c-adc1-08ae2c45c1db" />



