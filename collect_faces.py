import cv2
import os

name = input("Type the person's name: ").strip()
folder = os.path.join("dataset", name)
os.makedirs(folder, exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open the webcam.")

print("Look at the camera and move your head a little. Press q to stop.")

count = 0
frames = 0
while count < 40:
    ok, frame = camera.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(gray, 1.1, 4, minSize=(80, 80))
    frames += 1

    for (x, y, w, h) in faces[:1]:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # save one face picture every 5 frames
        if frames % 5 == 0:
            face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            cv2.imwrite(os.path.join(folder, f"{count}.jpg"), face)
            count += 1

    cv2.putText(frame, f"Saved: {count}/40", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Collect faces - press q to stop", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Done. Saved", count, "pictures in", folder)