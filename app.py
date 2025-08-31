import cv2
import numpy as np
from tensorflow.keras.models import load_model
from flask import Flask, render_template, Response, redirect, url_for

# Load model
model = load_model("dicnn_fer2013.h5")

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

app = Flask(__name__)

# OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Global video capture object
cap = None
camera_on = False

def generate_frames():
    global cap, camera_on
    while camera_on:
        success, frame = cap.read()
        if not success:
            break
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi_gray = roi_gray.astype("float32") / 255.0
                roi_gray = np.expand_dims(roi_gray, axis=-1)
                roi_gray = np.expand_dims(roi_gray, axis=0)

                preds = model.predict(roi_gray, verbose=0)
                label = emotion_labels[np.argmax(preds)]
                confidence = np.max(preds) * 100

                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, f"{label} ({confidence:.1f}%)",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0,255,0), 2)

            # Encode to JPEG
            ret, buffer = cv2.imencode(".jpg", frame)
            frame = buffer.tobytes()

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

@app.route("/")
def index():
    return render_template("index.html", camera_on=camera_on)

@app.route("/start")
def start():
    global cap, camera_on
    if not camera_on:
        cap = cv2.VideoCapture(0)
        camera_on = True
    return redirect(url_for("index"))

@app.route("/stop")
def stop():
    global cap, camera_on
    camera_on = False
    if cap:
        cap.release()
        cap = None
    return redirect(url_for("index"))

@app.route("/video_feed")
def video_feed():
    if camera_on:
        return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    else:
        return "Camera is stopped."

if __name__ == "__main__":
    app.run(debug=True)
