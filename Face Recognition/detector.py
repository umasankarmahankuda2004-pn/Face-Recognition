import time
import numpy as np
import cv2

# Load the face recognizer model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('face-trainner.yml')

# Load the face cascade classifier
cascadePath = "haarcascade_frontalface_default.xml"
faceCascade = cv2.CascadeClassifier(cascadePath)

# Define font properties for displaying text on faces
fontface = cv2.FONT_HERSHEY_COMPLEX
fontscale = 1
fontcolor = (255, 255, 255)

# Define the names corresponding to recognized face IDs
names = ['USHA', 'PRAVIN']

# Configure the camera
cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

# Define minimum face width and height for detection
minW = 0.1 * cam.get(3)
minH = 0.1 * cam.get(4)

# Define confidence threshold for face recognition
confidence_threshold = 70

try:
    while True:
        # Read frame from the camera
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        faces = faceCascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(int(minW), int(minH)),
        )

        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw rectangle around the face
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Perform face recognition
            id, confidence = recognizer.predict(gray[y:y + h, x:x + w])

            # Determine the name of the recognized person based on confidence level
            if confidence < confidence_threshold:
                if 0 <= id < len(names):
                    person_name = names[id]
                else:
                    person_name = "Unknown"
            else:
                person_name = "Unknown"

            # Display the name and confidence level on the face
            cv2.putText(img, f"{person_name} {round(100 - confidence)}%", (x + w, y + h), fontface, fontscale, fontcolor)

        # Display the frame with detected faces
        cv2.imshow('Face', img)

        # Check for user input to quit the program
        user_input = cv2.waitKey(1)
        if user_input == ord('q'):
            break

except KeyboardInterrupt:
    print("Exiting the program.")
    cam.release()
    cv2.destroyAllWindows()
