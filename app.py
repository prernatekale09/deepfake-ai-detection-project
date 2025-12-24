from flask import Flask, request, jsonify
import os
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

# Initialize Flask app
app = Flask(__name__)

# Set up allowed file types and upload folder
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the deepfake detection model
model = tf.keras.models.load_model('deepfake_model.h5')  # Replace with your actual model file

# Dummy prediction function
def predict_image(image_path):
    # Load and preprocess the image
    image = Image.open(image_path).resize((224, 224))  # Assuming the model expects 224x224 images
    image_array = np.array(image) / 255.0  # Normalize the image
    image_array = np.expand_dims(image_array, axis=0)

    # Predict using the model
    prediction = model.predict(image_array)
    accuracy = prediction[0][0]  # Assuming a binary classification model
    result = "Deepfake" if accuracy > 0.5 else "Real"
    return result, accuracy

def predict_video(video_path):
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    prediction_accuracy = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame (resize and normalize)
        frame_resized = cv2.resize(frame, (224, 224))
        frame_normalized = frame_resized / 255.0
        frame_array = np.expand_dims(frame_normalized, axis=0)

        # Predict for each frame (or a sample of frames)
        prediction = model.predict(frame_array)
        prediction_accuracy += prediction[0][0]
        frame_count += 1

    cap.release()
    # Calculate the average prediction accuracy for all frames
    prediction_accuracy /= frame_count
    result = "Deepfake" if prediction_accuracy > 0.5 else "Real"
    return result, prediction_accuracy

# Helper function to check if the file type is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Define the prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Check if it's an image or video and process accordingly
        if filename.lower().endswith(('png', 'jpg', 'jpeg')):
            prediction, accuracy = predict_image(filepath)
        else:
            prediction, accuracy = predict_video(filepath)

        return jsonify({
            'prediction': prediction,
            'accuracy': round(accuracy * 100, 2)
        })

    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True)
