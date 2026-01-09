import cv2
import mediapipe as mp

cap = cv2.VidéoCapture(0)

while cap.IsOpened() :
    ret, frame = cap.read()

    if not ret :
        break                                                           k


    if cv2.waitKey(10) & 0xFF == ord('q') :
        break