import cv2

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

image = cv2.imread("snapshot.jpg")
if image is None:
    raise SystemExit("Could not find snapshot.jpg in this folder.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.equalizeHist(gray)
faces = detector.detectMultiScale(gray, 1.05, 2, minSize=(40, 40))

for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

print("Faces found:", len(faces))
cv2.imwrite("result.jpg", image)
print("Saved result.jpg")