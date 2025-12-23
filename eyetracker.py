import cv2
import dlib
import numpy as np

PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)

LEFT_EYE_POINTS = list(range(36, 42))
RIGHT_EYE_POINTS = list(range(42, 48))

def shape_to_np(shape):
    coords = np.zeros((68, 2), dtype=int)
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

def eye_aspect_ratio(eye):
    # Calcola le distanze euclidee verticali
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    # Calcola la distanza orizzontale
    C = np.linalg.norm(eye[0] - eye[3])
    # Formula EAR
    ear = (A + B) / (2.0 * C)
    return ear

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Errore: webcam non trovata")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            shape = predictor(gray, face)
            landmarks = shape_to_np(shape)

            left_eye = landmarks[LEFT_EYE_POINTS]
            right_eye = landmarks[RIGHT_EYE_POINTS]

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)

            ear_avg = (left_ear + right_ear) / 2.0

            # Disegna i contorni degli occhi
            cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, (0, 255, 0), 1)

            if ear_avg < 0.15: #soglia
                status = "Occhi chiusi"
                color = (0, 0, 255)  # rosso
            else:
                status = "Occhi aperti"
                color = (0, 255, 0)  # verde

            cv2.putText(frame, status, (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Eye Tracker EAR", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC per uscire
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
