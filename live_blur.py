import cv2

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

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
        face_area = frame[y:y+h, x:x+w]
        frame[y:y+h, x:x+w] = cv2.GaussianBlur(face_area, (51, 51), 30)

    cv2.imshow("Live Blur - press q to quit", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped: you pressed q.")
        break

camera.release()
cv2.destroyAllWindows()