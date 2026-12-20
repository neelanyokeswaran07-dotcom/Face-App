import cv2

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)
smile_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)

if detector.empty():
    raise SystemExit("Could not load the face detector file.")

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open the webcam.")

print("Started. Click the video window and press q to quit.")

while True:
    ok, frame = camera.read()
    if not ok:
        print("Stopped: camera gave no picture.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        face_gray = gray[y:y+h, x:x+w]
        eyes = eye_detector.detectMultiScale(face_gray, 1.1, 10)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (x + ex, y + ey),
                          (x + ex + ew, y + ey + eh), (255, 0, 0), 2)

        lower_face = gray[y + h // 2 : y + h, x : x + w]
        smiles = smile_detector.detectMultiScale(lower_face, 1.7, 20)
        if len(smiles) > 0:
            cv2.putText(frame, "Smiling :)", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Face Detection - press q to quit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        cv2.imwrite("snapshot.jpg", frame)
        print("Saved snapshot.jpg")
    if key == ord("q"):
        print("Stopped: you pressed q.")
        break

camera.release()
cv2.destroyAllWindows()