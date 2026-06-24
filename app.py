from flask import Flask, render_template, Response, request
import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Load model
try:
    model = load_model('model/face_swap_detector.h5')
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

IMG_SIZE = 128
UPLOAD_FOLDER = 'uploads'
TEMP_FRAMES_FOLDER = os.path.join(UPLOAD_FOLDER, 'temp_frames')

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_FRAMES_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def prepare_frame(frame):
    try:
        img_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE)) / 255.0
        img_expanded = np.expand_dims(img_resized, axis=0)
        return img_expanded
    except Exception as e:
        print(f"Error preparing frame: {e}")
        return None

def detect_frame(frame):
    if model is not None:
        prepared = prepare_frame(frame)
        if prepared is not None:
            prediction = model.predict(prepared)[0][0]
            if prediction > 0.5:
                return "Fake", prediction
            else:
                return "Real", 1 - prediction
    return "Model Not Loaded", 0.0

@app.route('/')
def home():
    return render_template('upload.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    print("▶ Upload POST route hit ✅")

    if 'video' not in request.files:
        print("❌ No video part in request")
        return render_template('upload.html', upload_result='No file part')

    file = request.files['video']
    if file.filename == '':
        print("❌ No file selected")
        return render_template('upload.html', upload_result='No selected file')

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"📁 Video saved to: {filepath}")

        # Run analysis
        real_pct, fake_pct, result = analyze_video(filepath)

        print(f"✅ Real: {real_pct:.2f}%, Fake: {fake_pct:.2f}%")
        print(f"🧠 Result: {result}")

        return render_template('upload.html',
                               upload_result=result,
                               real_percentage=f"{real_pct:.2f}%",
                               fake_percentage=f"{fake_pct:.2f}%")

def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    processed_frames = 0
    real_count = 0
    fake_count = 0
    frame_skip = 2  # Analyze every 3rd frame
    fake_threshold = 0.6

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_skip == 0:
            if frame is not None:
                label, _ = detect_frame(frame)
                if label == "Fake":
                    fake_count += 1
                elif label == "Real":
                    real_count += 1
                processed_frames += 1

        frame_count += 1

    cap.release()

    if processed_frames > 0:
        real_pct = (real_count / processed_frames) * 100
        fake_pct = (fake_count / processed_frames) * 100
        overall_result = "The video is likely FAKE." if (fake_pct / 100) > fake_threshold else "The video is likely REAL."
        return real_pct, fake_pct, overall_result
    else:
        return 0.0, 0.0, "Could not process video."

if __name__ == '__main__':
    app.run(debug=True)



