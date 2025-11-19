## WBC Model — Overview

This document summarizes the CNN model used in `wbc.py`, its exact input/output expectations, compatibility and runtime notes, what the code is trying to do, known limitations, and quick checks you can run locally.

## Model architecture

- Keras (tf.keras) Sequential model:
  - Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3))
  - MaxPooling2D((2,2))
  - Conv2D(64, (3,3), activation='relu')
  - MaxPooling2D((2,2))
  - Flatten()
  - Dense(128, activation='relu')
  - Dropout(0.5)
  - Dense(5, activation='softmax')

Compile/training details:
- optimizer: adam
- loss: categorical_crossentropy
- metrics: ['accuracy']
- training epochs (in script): 15

Model file saved/loaded as: `wbc_model.h5` (HDF5 format)

## Input (preprocessing)

- Images read with OpenCV (`cv2.imread`). OpenCV reads images as BGR by default.
- Each patch/image is resized to `IMG_SIZE = (64, 64)` using `cv2.resize`.
- Values are converted to `float32` and normalized with `/ 255.0`.
- Model expects inputs shaped `(batch_size, 64, 64, 3)` with channels-last.

Important: color order must be consistent between training and inference (BGR vs RGB).

## Output and postprocessing

- Model output: softmax vector length 5 per input patch → shape `(batch_size, 5)`.
- Class mapping used in script (indices):
  - 0: Neutrophil
  - 1: Lymphocyte
  - 2: Monocyte
  - 3: Eosinophil
  - 4: Basophil
- Inference flow in `wbc.py`:
  - Extract 64×64 patches with a sliding window (step default 32).
  - Predict probabilities for each patch.
  - For each prediction, choose argmax class and increment per-class counts.
  - Aggregate `counts`, `total_wbc`, and `percentages` per image and overall.

API output (`/analyze`): JSON with `overall_counts`, `overall_percentages`, `per_image_results`, and `testing_id`.

## Compatibility & dependencies

- Framework: TensorFlow 2.x (script imports `tensorflow.keras`). Use a TF 2.x release (2.4+ recommended).
- Required Python packages (explicitly imported in `wbc.py`):
  - tensorflow
  - flask
  - flask_cors
  - opencv-python
  - numpy
  - scikit-learn
  - mysql-connector-python

- GPU: supported when installing TF with GPU support and matching CUDA/cuDNN. Otherwise CPU-only works.
- Model format: `.h5` Keras model — loadable with `tensorflow.keras.models.load_model`.
- OS: script is cross-platform (works on Windows) as long as Python packages are installed.

## What the code is trying to do

- Purpose: detect/classify white blood cells (WBC) in microscope images into 5 classes and provide counts/percentages.
- Approach: patch-based classification via sliding-window. It approximates detection by classifying overlapping patches and counting predicted classes.
- Deployment: exposes a Flask `/analyze` endpoint to accept uploaded images, processes each image, writes results to a MySQL `analysis` table, and returns JSON.

## Limitations & edge cases

- No confidence threshold: every patch contributes via argmax, which can cause false positives.
- Overlapping patches double-count cells (sliding window overlap).
- No explicit localization returned (coordinates are available but not included in API responses).
- Color ordering: OpenCV BGR vs typical RGB — must match training pipeline.
- Model capacity: relatively shallow network; transfer learning or deeper models may yield better accuracy.
- Hardcoded paths and DB credentials: not production-ready.

## Suggested low-risk improvements

- Apply a confidence threshold: ignore patches with `max(prob) < 0.5` (tunable).
- Cluster overlapping positive patches (e.g., by IoU or distance) and count clusters instead of raw patches.
- Return coordinates and confidences for each detected cluster in the API for review.
- Move dataset paths, DB credentials, and window parameters into a config or environment variables.
- Consider object detection models (YOLO, SSD, Faster R-CNN) for precise localization.

## Quick checks you can run locally

1) Print model summary (requires `wbc_model.h5` & dependencies):

```powershell
python -c "from tensorflow.keras.models import load_model; m=load_model('wbc_model.h5'); m.summary()"
```

2) Run a tiny inference script to confirm shape compatibility:

```python
import numpy as np
from tensorflow.keras.models import load_model
m = load_model('wbc_model.h5')
x = np.zeros((1,64,64,3), dtype='float32')
p = m.predict(x)
print('input shape:', x.shape)
print('output shape:', p.shape)
print('probabilities:', p)
```

3) Test the Flask endpoint (when app is running):

```powershell
Invoke-RestMethod -Uri http://localhost:5000/analyze -Method Post -Form @{ images = Get-Item 'C:\path\to\image.jpg'; email = 'test@example.com' } -ContentType 'multipart/form-data'
```

## Current todo checklist

- [x] Read and analyze `wbc.py`
- [x] Extract input/output shapes
- [x] Assess compatibility
- [ ] Explain purpose and flow
- [ ] Suggest improvements and tests

## Notes

- The `sliding_window` function returns patch coordinates; if you want localization in the API response, we can modify `classify_wbcs` and the endpoint to include coordinates and confidences.

If you'd like, I can:
- run a runtime model summary using any `wbc_model.h5` present in the project,
- add a confidence threshold and clustering to the code and tests,
- or create a small unit test that loads the model and runs a sample image through `classify_wbcs`.
