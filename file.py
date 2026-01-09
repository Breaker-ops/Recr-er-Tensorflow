import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic


with mp_holistic.Holistic(min_detection_confidence = 0.5, min_tracking_confidence = 0.5) as holistic :
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Aucune frame reçue.")
            break
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultat = holistic.process(image)
        mp_drawing.draw_landmarks(image, resultat.pose_landmarks, mp_holistic.POSE_CONNECTIONS, 
                                  mp_drawing.DrawingSpec(thickness=4, color=(0, 255, 0), circle_radius=2),
                                  mp_drawing.DrawingSpec(thickness=4, color=(0, 255, 0), circle_radius=2)
                                  )
        mp_drawing.draw_landmarks(image, resultat.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                  mp_drawing.DrawingSpec(thickness=2, color=(0, 255, 0), circle_radius=1),)
        mp_drawing.draw_landmarks(image, resultat.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                  mp_drawing.DrawingSpec(thickness=2, color=(0, 255, 0), circle_radius=1),)
        mp_drawing.draw_landmarks(image, resultat.face_landmarks, mp_holistic.FACEMESH_CONTOURS, 
                                  mp_drawing.DrawingSpec(thickness=1, color=(0, 255, 0), circle_radius=1),
                                  mp_drawing.DrawingSpec(thickness=1, color=(0, 255, 0), circle_radius=1))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = cv2.flip(image, 1)
        cv2.imshow("Recognition", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()