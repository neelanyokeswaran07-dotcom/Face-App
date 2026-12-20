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
    face_area = image[y:y+h, x:x+w]
    image[y:y+h, x:x+w] = cv2.GaussianBlur(face_area, (51, 51), 30)

print("Faces blurred:", len(faces))
cv2.imwrite("blurred.jpg", image)
print("Saved blurred.jpg")