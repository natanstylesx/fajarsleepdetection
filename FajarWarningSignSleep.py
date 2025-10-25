import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import pygame
import os
from gtts import gTTS

pygame.mixer.init()

if not os.path.exists("peringatan.mp3"):
    tts = gTTS("Fajar kamu terdeteksi mengantuk! silahkan untuk menutup system!", lang="id")
    tts.save("peringatan.mp3")

def play_warning():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load("peringatan.mp3")
        pygame.mixer.music.play(-1)

def stop_warning():
    pygame.mixer.music.stop()

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 640)
cap.set(4, 480)

ear_buffer = deque(maxlen=15)
mar_buffer = deque(maxlen=15)

EYE_AR_THRESH = 0.23
EYE_AR_CONSEC_FRAMES = 20
MAR_THRESH = 0.6  
COUNTER = 0
ALERT_ON = False

def eye_aspect_ratio(landmarks, eye_indices):
    eye = np.array([(landmarks[i][0], landmarks[i][1]) for i in eye_indices])
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(landmarks):
    top = landmarks[13]   # bibir atas tengah
    bottom = landmarks[14]  # bibir bawah tengah
    left = landmarks[78]   # bibir kiri
    right = landmarks[308] # bibir kanan

    vertical = np.linalg.norm(np.array(top) - np.array(bottom))
    horizontal = np.linalg.norm(np.array(left) - np.array(right))
    return vertical / horizontal

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            leftEAR = eye_aspect_ratio(landmarks, LEFT_EYE)
            rightEAR = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear = (leftEAR + rightEAR) / 2.0
            ear_buffer.append(ear)
            avg_ear = np.mean(ear_buffer)

            mar = mouth_aspect_ratio(landmarks)
            mar_buffer.append(mar)
            avg_mar = np.mean(mar_buffer)

            if avg_ear < EYE_AR_THRESH or avg_mar > MAR_THRESH:
                COUNTER += 1
                if COUNTER >= EYE_AR_CONSEC_FRAMES:
                    ALERT_ON = True
                    play_warning()

                    cv2.rectangle(frame, (40, 40), (600, 110), (0, 0, 255), -1)
                    cv2.putText(frame, "FAJAR TERDETEKSI MENGANTUK!", (50, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, "Silahkan segera matikan sistem!", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                COUNTER = 0
                if ALERT_ON:
                    ALERT_ON = False
                    stop_warning()

            for idx in LEFT_EYE + RIGHT_EYE + [13, 14, 78, 308]:
                cv2.circle(frame, landmarks[idx], 2, (255, 0, 0), -1)

    cv2.imshow("Deteksi Ngantuk & Menguap", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
