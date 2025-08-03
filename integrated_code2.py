import cv2
import numpy as np
import dlib
from imutils import face_utils
import mediapipe as mp
from gaze_tracking import GazeTracking
from keras.models import load_model

# Initialize the webcam
cap = cv2.VideoCapture(0)

# Initialize dlib face detector and facial landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(r"gaze_tracking\Trained_models\shape_predictor_68_face_landmarks.dat")

# Initialize MediaPipe for face orientation
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize GazeTracking
gaze = GazeTracking()

# Load the facial expression model
emotion_model = load_model(r"face_emotion_detection.h5")

# Load the Haar Cascade for face detection
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Weightages for concentration percentage
gaze_weight = 0.3
drowsiness_weight = 0.3
orientation_weight = 0.25
expression_weight = 0.15

# Emotion labels
emotion_labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

# No-face tracking adjustment
no_face_counter = 0
no_face_threshold = 10  # Tolerate up to 10 frames with no face

# Helper functions
def compute(ptA, ptB):
    """Compute Euclidean distance."""
    return np.linalg.norm(ptA - ptB)

def blinked(a, b, c, d, e, f):
    """Detect blinking based on eye landmarks."""
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)
    return 0 if ratio <= 0.21 else 1 if ratio <= 0.25 else 2

def get_head_orientation(landmarks, img_w, img_h):
    """Determine head orientation angles using 3D landmarks."""
    face_2d = []
    face_3d = []

    for idx, lm in enumerate(landmarks.landmark):
        if idx in [33, 263, 1, 61, 291, 199]:
            x, y = int(lm.x * img_w), int(lm.y * img_h)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])

    face_2d = np.array(face_2d, dtype=np.float64)
    face_3d = np.array(face_3d, dtype=np.float64)

    focal_length = 1 * img_w
    cam_matrix = np.array([[focal_length, 0, img_h / 2],
                           [0, focal_length, img_w / 2],
                           [0, 0, 1]])
    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return angles[0] * 360, angles[1] * 360, angles[2] * 360

while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)  # Flip the webcam horizontally
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)
    expression_score = 0
    expression_color = (0, 0, 255)  # Default to red for non-concentrating

    if not faces:
        no_face_counter += 1
        if no_face_counter > no_face_threshold:
            cv2.putText(frame, "No Face Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        no_face_counter = 0
        for face in faces:
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            landmarks = predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)

            # Blink detection
            left_blink = blinked(landmarks[36], landmarks[37], landmarks[38], landmarks[41], landmarks[40], landmarks[39])
            right_blink = blinked(landmarks[42], landmarks[43], landmarks[44], landmarks[47], landmarks[46], landmarks[45])

            drowsy_status = "Active :)"
            drowsy_score = drowsiness_weight
            if left_blink == 0 or right_blink == 0:
                drowsy_status = "Sleeping!!!"
                drowsy_score = 0
            elif left_blink == 1 or right_blink == 1:
                drowsy_status = "Drowsy!"
                drowsy_score = drowsiness_weight * 0.5

            # Head orientation detection
            results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            orientation_status = "Looking Forward"
            orientation_score = orientation_weight
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    x, y, z = get_head_orientation(face_landmarks, frame.shape[1], frame.shape[0])
                    if y < -10:
                        orientation_status = "Looking Left"
                        orientation_score = 0
                    elif y > 10:
                        orientation_status = "Looking Right"
                        orientation_score = 0
                    elif x < -10:
                        orientation_status = "Looking Down"
                        orientation_score = orientation_weight * 0.5
                    elif x > 10:
                        orientation_status = "Looking Up"
                        orientation_score = orientation_weight * 0.5

            # Gaze tracking
            gaze.refresh(frame)
            gaze_status = "Looking Center"
            gaze_score = gaze_weight
            if not gaze.pupils_located:
                gaze_status = "No Face Detected"
                gaze_score = 0
            elif gaze.is_blinking():
                gaze_status = "Blinking"
                gaze_score = gaze_weight * 0.5
            elif gaze.is_right():
                gaze_status = "Looking Left"
                gaze_score = 0
            elif gaze.is_left():
                gaze_status = "Looking Right"
                gaze_score = 0

            # Facial Expression Analysis
            face_img = gray[y1:y2, x1:x2]
            if face_img.size > 0:
                face_img = cv2.resize(face_img, (48, 48))
                face_img = face_img.reshape(1, 48, 48, 1) / 255.0
                emotion_pred = emotion_model.predict(face_img)
                detected_emotion = emotion_labels[np.argmax(emotion_pred)]

                if detected_emotion in ['neutral', 'happy']:
                    expression_score = expression_weight
                    expression_color = (0, 255, 0)  # Green for concentrating
                else:
                    expression_score = 0
                    expression_color = (0, 0, 255)  # Red for non-concentrating

                cv2.putText(frame, f"Expression: {detected_emotion}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, expression_color, 2)

            # Concentration Percentage
            concentration_percentage = int((drowsy_score + gaze_score + orientation_score + expression_score) * 100)
            text_color = (0, 255, 0) if concentration_percentage >= 50 else (0, 0, 255)

            if drowsy_status=="Sleeping!!!":
                concentration_percentage=0

            # Display outputs
            cv2.putText(frame, f"Drowsiness: {drowsy_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if drowsy_status == "Active :)" else (0, 0, 255), 2)
            cv2.putText(frame, f"Orientation: {orientation_status}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if "Forward" in orientation_status else (0, 0, 255), 2)
            cv2.putText(frame, f"Gaze: {gaze_status}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if gaze_status == "Looking Center" else (0, 0, 255), 2)
            cv2.putText(frame, f"Concentration: {concentration_percentage}%", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)

    # Show the final frame
    cv2.imshow("Concentration Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Exit on ESC key
        break

cap.release()
cv2.destroyAllWindows()