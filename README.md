# Virtual Notepad — Gesture-Based Drawing & Digit Recognition
---

## What this project does
A real-time virtual canvas controlled entirely by hand gestures via webcam. Draw with your finger, switch colours, control brightness and volume — no mouse or keyboard needed. Tap the **Predict** button to recognise any digit you draw using a CNN trained on MNIST.

---

## Tech Stack
- **MediaPipe** — hand landmark detection (21 keypoints per hand)
- **OpenCV** — real-time webcam frame processing
- **TensorFlow / Keras** — CNN trained on MNIST for digit recognition
- **NumPy** — feature extraction and array operations

---

## Features
| Feature | Description |
|---|---|
| Freehand drawing | Draw on a canvas using your index finger with colour switching |
| Digit recognition | Tap the Predict button to classify any drawn digit via MNIST CNN |
| Brightness control | Control screen brightness using hand gesture |
| Volume control | Adjust system volume using finger distance |
| Drag and drop | Drag saved images using pinch gesture |
| Screen pause | Screen pauses when 4 or more fingers are shown |

**Controls:** Press `s` to save canvas — press `q` to quit

---

## ML Notebooks
| Notebook | What it covers |
|---|---|
| `python-numpy-softmax-basics.ipynb` | NumPy operations, softmax from scratch, matplotlib |
| `ml-concepts-numpy-pandas.ipynb` | ML theory notes, Pandas DataFrames, NumPy stats |
| `activation-functions-mlp-from-scratch.ipynb` | Sigmoid, Tanh, ReLU, MLP — pure NumPy, no framework |
| `cnn-cifar100-image-classification.ipynb` | Deep CNN on CIFAR-100 (100-class classification) |
| `vgg16-transfer-learning-cifar10.ipynb` | VGG16 fine-tuned on CIFAR-10, ~61% test accuracy |
| `cnn-pneumonia-detection-xray.ipynb` | CNN for chest X-ray binary classification (Kaggle dataset) |
| `cnn-fashion-mnist-classification.ipynb` | CNN on Fashion MNIST, ~91% test accuracy |

---

## How to Run

```bash
pip install opencv-python mediapipe tensorflow numpy
python VirtualNotepad.py
```

> **Note:** The saved MNIST CNN model is hosted on Google Drive. The download link is inside the `cnnmodel` file in this repo.

---

## Project Structure
```
├── VirtualNotepad.py          # Main application — gesture canvas + digit recognition
├── HandTrackingModule.py      # MediaPipe hand tracking wrapper
├── BrightnessHandGesture.ipynb # Brightness control via gestures
├── DragAndDrop.py             # Drag and drop using hand gestures
├── Pause.py                   # Screen pause on 4+ fingers
├── MnistModel.ipynb           # CNN training notebook for digit recognition
├── cnnmodel                   # Google Drive link to saved model weights
├── headerImages/              # UI header images for the canvas toolbar
└── notebooks/                 # ML learning notebooks (Assignments 1–3)
```

---
