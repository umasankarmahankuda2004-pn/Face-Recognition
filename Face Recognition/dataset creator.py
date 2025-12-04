import numpy as np
import cv2
import os
from flask import Flask, render_template, request, redirect, url_for, flash, Response
import threading
import time

app = Flask(__name__)
app.secret_key = 'your_super_secret_key_here' # **IMPORTANT: Change this to a strong, random key!**

# Directory to store captured face images
DATASET_DIR = 'dataset'
if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)

# Initialize face detector
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Global variables for camera control and face capture state
camera = None
is_capturing_faces = False
current_user_id = None
current_sample_num = 0
capture_limit = 30 # Number of samples to capture per user

# A dictionary to store registered users (for demonstration; use a database in production)
registered_users = {}

# --- Helper function for generating video frames ---
def generate_frames():
    global camera, is_capturing_faces, current_sample_num, current_user_id, capture_limit

    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0) # Attempt to open camera

    if not camera.isOpened():
        print("Error: Could not open camera.")
        return

    while True:
        success, frame = camera.read()
        if not success:
            print("Error: Failed to read frame from camera.")
            break

        if is_capturing_faces and current_user_id:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

                # Capture logic - only save if within limit
                if current_sample_num < capture_limit:
                    img_path = os.path.join(DATASET_DIR, f"User.{current_user_id}.{current_sample_num}.jpg")
                    cv2.imwrite(img_path, gray[y:y+h, x:x+w])
                    current_sample_num += 1
                    cv2.putText(frame, f"Capturing: {current_sample_num}/{capture_limit}",
                                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    is_capturing_faces = False # Stop capturing once limit is reached
                    flash(f'Successfully captured {capture_limit} faces for User ID: {current_user_id}.', 'success')


            if current_sample_num >= capture_limit:
                is_capturing_faces = False # Ensure it stops
                current_user_id = None # Reset for next capture

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.05) # Small delay to reduce CPU usage

# --- Flask Routes ---

@app.route('/')
def index():
    return render_template('index.html', users=registered_users)

@app.route('/register', methods=['POST'])
def register_user():
    global is_capturing_faces, current_user_id, current_sample_num

    user_id = request.form['user_id'].strip()
    name = request.form['name'].strip()

    if not user_id.isdigit():
        flash('User ID must be numeric.', 'error')
        return redirect(url_for('index'))

    if not name:
        flash('Full Name cannot be empty.', 'error')
        return redirect(url_for('index'))

    if user_id in registered_users:
        flash(f'User ID {user_id} already exists. Please use a different ID.', 'error')
        return redirect(url_for('index'))

    # Start the face capture process
    registered_users[user_id] = name
    current_user_id = user_id
    current_sample_num = 0 # Reset sample counter for new user
    is_capturing_faces = True

    flash(f'Starting face capture for {name} (ID: {user_id}). Please look at the camera.', 'info')
    return redirect(url_for('index'))

@app.route('/stream')
def video_stream():
    # This route provides the live video feed to the browser
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/release_camera', methods=['POST'])
def release_camera():
    global camera, is_capturing_faces, current_user_id
    is_capturing_faces = False
    current_user_id = None
    if camera:
        camera.release()
        camera = None # Set to None so it re-initializes on next request
    cv2.destroyAllWindows() # Ensures any cv2 windows are closed
    flash('Camera released.', 'info')
    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(debug=True, threaded=True) # Run in debug mode for development, threaded for camera stream
