# Face Swap Detection Using DeepFake Videos

## Overview

This project is a Deep Learning-based web application that detects face-swapped (DeepFake) videos. The system analyzes video frames using a trained CNN model and classifies videos as REAL or FAKE through a Flask-based web interface.

## Features

* Upload and analyze video files (.mp4, .avi)
* Frame-by-frame DeepFake detection
* Real and Fake percentage calculation
* User-friendly Flask web application
* Confidence-based prediction results

## Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Flask
* HTML
* CSS

## Project Structure

* `app.py` – Main Flask application
* `detect.py` – Detection logic
* `extract_frames.py` – Frame extraction module
* `models.py` – Model-related functions
* `train_model.py` – Model training script
* `templates/` – Frontend HTML pages
* `model/` – Trained model files

## Working

1. Upload a video through the web interface.
2. Frames are extracted and preprocessed.
3. The trained CNN model predicts whether each frame is Real or Fake.
4. The system calculates Real and Fake percentages.
5. The final prediction is displayed to the user.

## Future Enhancements

* Real-time webcam-based DeepFake detection
* CNN-LSTM architecture for improved accuracy
* Cloud deployment
* Enhanced visualization and reporting
