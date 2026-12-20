import cv2
import os
import json
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()

images = []
labels = []
names = {}

if not os.path.isdir("dataset"):
    raise SystemExit("No dataset folder. Run collect_faces.py first.")

for label, person in enumerate(sorted(os.listdir("dataset"))):
    folder = os.path.join("dataset", person)
    if not os.path.isdir(folder):
        continue
    names[label] = person
    for file in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, file), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append(img)
            labels.append(label)

print("Pictures found:", len(images), "| People:", list(names.values()))
if len(images) < 10:
    raise SystemExit("Too few pictures. Run collect_faces.py again.")

recognizer.train(images, np.array(labels))
recognizer.write("model.yml")
with open("names.json", "w") as f:
    json.dump(names, f)
print("Training done. Saved model.yml and names.json")