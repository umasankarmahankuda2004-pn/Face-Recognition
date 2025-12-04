import cv2
import os
import numpy as np
from PIL import Image

# Initialize face recognizer
facerecognizer = cv2.face.LBPHFaceRecognizer_create()

# Path to dataset
path = 'dataset'

# Load the face detection classifier
detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faceSamples = []  # List to hold face samples
    ids = []  # List to hold corresponding IDs
    
    for imagePath in imagePaths:
        # Open the image and convert it to grayscale
        PIL_img = Image.open(imagePath).convert('L')  # Convert to grayscale
        img_numpy = np.array(PIL_img, 'uint8')  # Convert image to numpy array
        
        # Get the ID from the filename (assuming filename format 'subject.ID.jpg')
        id = int(os.path.split(imagePath)[-1].split(".")[1])
        
        # Detect faces in the image
        faces = detector.detectMultiScale(img_numpy)
        
        for (x, y, w, h) in faces:
            # Extract the face from the image
            faceSamples.append(img_numpy[y:y+h, x:x+w])
            ids.append(id)  # Add the ID to the list
            
    return faceSamples, ids

print("\n [INFO] Training faces... please wait.")

# Get face samples and IDs
faces, ids = getImagesAndLabels(path)

# Train the face recognizer
facerecognizer.train(faces, np.array(ids))

# Save the trained model
facerecognizer.save('face-trainer.yml')

cv2.destroyAllWindows()

print("\n [INFO] Training completed.")
