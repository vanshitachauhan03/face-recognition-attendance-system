# Face Recognition Attendance System

import cv2
import os
import numpy as np
from datetime import datetime

# Path to images
path = 'images'
images = []
classNames = []

# Load images
for img in os.listdir(path):
    curImg = cv2.imread(f'{path}/{img}')
    images.append(curImg)
    classNames.append(os.path.splitext(img)[0])

print("Loaded Students:", classNames)

# Function to encode faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = cv2.face.LBPHFaceRecognizer_create()
        encodeList.append(img)
    return encodeList

# Attendance marking
def markAttendance(name):
    with open('attendance.csv', 'r+') as f:
        dataList = f.readlines()
        nameList = []

        for line in dataList:
            entry = line.split(',')
            nameList.append(entry[0])

        if name not in nameList:
            now = datetime.now()
            timeString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{timeString}')

# Initialize camera
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)

    gray = cv2.cvtColor(imgS, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = faceCascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x*4, y*4), ((x+w)*4, (y+h)*4), (0, 255, 0), 2)
        name = "Student"

        cv2.putText(img, name, (x*4, y*4-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        markAttendance(name)

    cv2.imshow('Webcam', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
