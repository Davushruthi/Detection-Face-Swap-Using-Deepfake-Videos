import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
import sys

# Load the trained model
model = load_model('model/face_swap_detector.h5')
IMG_SIZE = 128  # Adjust based on your model's input size

def prepare_frame(frame):
    try:
        img_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE)) / 255.0
        img_expanded = np.expand_dims(img_resized, axis=0)
        return img_expanded
    except Exception as e:
        print(f"Error preparing frame: {e}")
        return None

def predict_on_frames(frames_folder):
    real_prob_sum = 0
    frame_count = 0
    for filename in os.listdir(frames_folder):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            frame_path = os.path.join(frames_folder, filename)
            frame = cv2.imread(frame_path)
            if frame is not None:
                prepared_frame = prepare_frame(frame)
                if prepared_frame is not None:
                    prediction = model.predict(prepared_frame)[0][0]
                    real_prob_sum += (1 - prediction)  # Assuming 0 is fake, 1 is real
                    frame_count += 1
    if frame_count > 0:
        avg_real_probability = real_prob_sum / frame_count
        if avg_real_probability > 0.5:
            return f"Real ({avg_real_probability:.2f})"
        else:
            return f"Fake ({1 - avg_real_probability:.2f})"
    else:
        return "Could not process frames."

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python detect.py <frames_folder>")
        sys.exit(1)
    frames_folder = sys.argv[1]
    prediction = predict_on_frames(frames_folder)
    print(prediction)