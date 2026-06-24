import tensorflow as tf

try:
    model = tf.keras.models.load_model('model/face_swap_detector.h5')
    print("Model loaded successfully from separate script.")
except Exception as e:
    print(f"Error loading model in separate script: {e}")