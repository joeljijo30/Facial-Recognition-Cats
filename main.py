import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path

from masking import face_shapes
from masking import hand_shapes

HAPPY_FACE_IMAGE = cv2.imread("resized_files/happy_face.jpg")
EYES_CLOSED_FACE_IMAGE = cv2.imread("resized_files/eyes_closed_face.jpg")
OPEN_MOUTH_FACE_IMAGE = cv2.imread("resized_files/open_mouth_face.jpg")
SIDE_EYE_FACE_IMAGE = cv2.imread("resized_files/side_eye_image.jpg")
FROWN_FACE_IMAGE = cv2.imread("resized_files/frown_face.jpg")
NEUTRAL_FACE_IMAGE = cv2.imread("resized_files/neutral_face.jpg")
FIGHTING_HAND_IMAGE = cv2.imread("resized_files/fight_hand.jpg")
MIDDLE_FINGER_HAND_IMAGE = cv2.imread("resized_files/middle_finger_hand.jpg")


def resize_files(input_dir, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        target_size = (311, 317)

        for file in input_dir.iterdir():
            if file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                continue

            img = cv2.imread(str(file))

            if img is None:
                continue

            resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(output_dir/file.name), resized)

def draw_face(result, frame):
    if result.face_landmarks:
        for face_landmarks in result.face_landmarks:
            vision.drawing_utils.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=vision.drawing_styles.get_default_face_mesh_tesselation_style()
            )
        
            vision.drawing_utils.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=vision.drawing_styles.get_default_face_mesh_contours_style()
            )

def draw_hand(hand_result, frame):
    if hand_result.hand_landmarks:
        for hand_landmarks in hand_result.hand_landmarks:
            vision.drawing_utils.draw_landmarks(
                image=frame,
                landmark_list=hand_landmarks,
                connections=vision.HandLandmarksConnections.HAND_CONNECTIONS,
                landmark_drawing_spec=vision.drawing_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=vision.drawing_styles.get_default_hand_connections_style()
            )
    


def main():
    try:
        base_options = python.BaseOptions(model_asset_path="media/face_landmarker.task")
    except Exception as e:
        print(f"Error loading models: {e}")

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1
        
    )

    HandLandmarker_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="media/hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )

    detector = vision.FaceLandmarker.create_from_options(options)
    hand_detector = vision.HandLandmarker.create_from_options(HandLandmarker_options)

    resize_files(Path("media"), Path("resized_files"))

    cap = cv2.VideoCapture(0)

    frame_timestamp_ms = 0

    while cap.isOpened():
        ret, frame = cap.read()

        status_text = ""

        if not ret:
            break

        rgb_frame= cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms += 33

        result = detector.detect_for_video(mp_image, frame_timestamp_ms)
        hand_result = hand_detector.detect_for_video(mp_image, frame_timestamp_ms)

        #Get rid of this portion of code to remove all face/hand tracking
        #------------------------------------------------------------------------
        #draw_face(result, frame)

        #draw_hand(hand_result, frame)

        #------------------------------------------------------------------------



        triggered_img = NEUTRAL_FACE_IMAGE

        if hand_result.hand_landmarks:
            hand_landmarks = hand_result.hand_landmarks[0]

            handLandMasking = hand_shapes(hand_landmarks)

            if handLandMasking.is_middle_extended():
                triggered_img = MIDDLE_FINGER_HAND_IMAGE
                status_text = "Middle Finger"
            elif handLandMasking.is_fist():
                triggered_img = FIGHTING_HAND_IMAGE
                status_text = "Fighting"
            

        if result.face_blendshapes and result.face_landmarks:
            shapes = {b.category_name: b.score for b in result.face_blendshapes[0]}
            landmarks = result.face_landmarks[0]

            faceLandMasking = face_shapes(landmarks, shapes)

            #CHANGE WHEN EXPOSED TO BETTER LIGHTING
            if faceLandMasking.is_frowning(frame):
                triggered_img = FROWN_FACE_IMAGE
                status_text = "FROWN"
            elif faceLandMasking.is_smiling():
                triggered_img = HAPPY_FACE_IMAGE
                status_text = "HAPPY"
            elif faceLandMasking.is_jawopen():
                triggered_img = OPEN_MOUTH_FACE_IMAGE
                status_text = "JAW OPEN"
            elif faceLandMasking.is_blinking():
                triggered_img = EYES_CLOSED_FACE_IMAGE
                status_text = "Eyes Closed"

            #gets confused with frown when in the same if else loop
            if faceLandMasking.is_sideeye():
                triggered_img = SIDE_EYE_FACE_IMAGE
                status_text = "Side Eye"
            


        cv2.putText(frame, f"State: {status_text}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        if triggered_img is not None:
            cv2.imshow("Reaction", triggered_img)
        elif cv2.getWindowProperty("Reaction", cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow("Reaction")
            

        cv2.imshow("Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()




