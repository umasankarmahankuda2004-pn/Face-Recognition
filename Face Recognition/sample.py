from flask import Flask, render_template, request, redirect, url_for, flash, Response
import cv2
import numpy as np
from PIL import Image
import os
import json

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')
USERS_FILE = os.path.join(BASE_DIR, 'users.json')
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

# Load or initialize users
if os.path.exists(USERS_FILE):
    with open(USERS_FILE, 'r') as f:
        users = json.load(f)
else:
    users = {}

if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)

@app.route('/')
def index():
    return render_template('index.html', users=users)

@app.route('/register', methods=['POST'])
def register():
    user_id = request.form['user_id']
    name = request.form['name']

    if not user_id.isdigit():
        flash("User ID must be a number", "error")
        return redirect(url_for('index'))

    users[user_id] = name
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f)

    cam = cv2.VideoCapture(0)
    detector = cv2.CascadeClassifier(CASCADE_PATH)

    sample_num = 0
    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            sample_num += 1
            cv2.imwrite(f"{DATASET_DIR}/User.{user_id}.{sample_num}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.imshow('Registering...', img)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break
        elif sample_num > 20:
            break

    cam.release()
    cv2.destroyAllWindows()
    flash("User registered and images captured!", "success")
    return redirect(url_for('index'))

@app.route('/train', methods=['POST'])
def train():
    def get_images_and_labels(path):
        image_paths = [os.path.join(path, f) for f in os.listdir(path)]
        face_samples, ids = [], []
        for image_path in image_paths:
            try:
                pil_image = Image.open(image_path).convert('L')
                image_np = np.array(pil_image, 'uint8')
                filename = os.path.split(image_path)[-1]
                id = int(filename.split(".")[1])
                face_samples.append(image_np)
                ids.append(id)
            except:
                continue
        return face_samples, ids

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = get_images_and_labels(DATASET_DIR)
    recognizer.train(faces, np.array(ids))
    recognizer.save(os.path.join(BASE_DIR, 'face-trainer.yml'))

    flash("Model trained successfully!", "success")
    return redirect(url_for('index'))

@app.route('/recognize')
def recognize_page():
    return render_template('recognize.html')

@app.route('/recognize_stream')
def recognize_stream():
    def generate_frames():
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(os.path.join(BASE_DIR, 'face-trainer.yml'))
        faceCascade = cv2.CascadeClassifier(CASCADE_PATH)
        cam = cv2.VideoCapture(0)
        name_map = {int(k): v for k, v in users.items()}

        while True:
            success, frame = cam.read()
            if not success:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = faceCascade.detectMultiScale(gray, 1.2, 5)

            for (x, y, w, h) in faces:
                id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                name = name_map.get(id, "Unknown") if confidence < 70 else "Unknown"
                confidence_text = f"{name} {round(100 - confidence)}%"
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, confidence_text, (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\r')

        cam.release()
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=True)