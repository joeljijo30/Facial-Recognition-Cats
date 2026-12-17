import cv2
import math

class face_shapes:
    def __init__(self, landmarks, shapes):
        self.landmarks = landmarks
        self.shapes = shapes

    def is_sideeye(self):
        nose_x = self.landmarks[1].x
        left_cheek_x = self.landmarks[234].x
        right_cheek_x = self.landmarks[454].x
        face_center_x = (left_cheek_x + right_cheek_x) / 2
        head_offset = nose_x - face_center_x  # 0.0 when facing straight ahead

        look_left = (self.shapes['eyeLookOutLeft'] + self.shapes['eyeLookInRight']) / 2
        look_right = (self.shapes['eyeLookOutRight'] + self.shapes['eyeLookInLeft']) / 2

        is_side_eye_left = (head_offset > 0.04) and (look_right > 0.35)
        is_side_eye_right = (head_offset < -0.04) and (look_left > 0.35)

        return is_side_eye_right or is_side_eye_left

    def is_frowning(self, frame):
        frown_score = (self.shapes['mouthFrownLeft'] + self.shapes["mouthFrownRight"])/2

        debug_info = f"Frown:{frown_score:.3f}"
        cv2.putText(frame, debug_info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return frown_score > 0.002

    def is_smiling(self):
        smile_score = (self.shapes['mouthSmileLeft'] + self.shapes['mouthSmileRight']) / 2
        return smile_score > 0.4

    def is_jawopen(self):
        jaw_open_score = self.shapes['jawOpen']
        return jaw_open_score > 0.5

    def is_blinking(self):
        return (self.shapes['eyeBlinkLeft'] > 0.4) and (self.shapes['eyeBlinkRight'] > 0.4)


class hand_shapes:
    def __init__(self, landmarks, shapes=None):
        self.landmarks = landmarks
        self.shapes = shapes

    def is_middle_extended(self):
        index_extended  = self.landmarks[8].y < self.landmarks[6].y
        middle_extended = self.landmarks[12].y < self.landmarks[10].y
        ring_extended   = self.landmarks[16].y < self.landmarks[14].y
        pinky_extended  = self.landmarks[20].y < self.landmarks[18].y

        thumb_tucked = abs(self.landmarks[4].x - self.landmarks[17].x) < abs(self.landmarks[3].x - self.landmarks[17].x)

        return middle_extended and not index_extended and not ring_extended and not pinky_extended and thumb_tucked

    def dist_2d(self, p1, p2):
        return math.hypot(p1.x - p2.x, p1.y - p2.y)


    def is_fist(self):
        wrist = self.landmarks[0]

        # Check if each finger tip is closer to the wrist than its PIP joint is
        finger_pairs = [
            (8, 6),   # Index: tip, pip
            (12, 10), # Middle: tip, pip
            (16, 14), # Ring: tip, pip
            (20, 18), # Pinky: tip, pip
        ]
        fingers_curled = all(
            self.dist_2d(self.landmarks[tip], wrist) < self.dist_2d(self.landmarks[pip], wrist)
            for tip, pip in finger_pairs
        )

        # Check that the thumb is tucked across/near the palm rather than extended out
        thumb_tip_to_pinky_base = self.dist_2d(self.landmarks[4], self.landmarks[17])
        thumb_ip_to_pinky_base = self.dist_2d(self.landmarks[3], self.landmarks[17])
        thumb_tucked = thumb_tip_to_pinky_base <= thumb_ip_to_pinky_base * 1.15

        return fingers_curled and thumb_tucked
