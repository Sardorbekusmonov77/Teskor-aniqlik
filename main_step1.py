import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import time
import math
import os
import urllib.request
from threading import Thread

# ==========================================
# 1. SOZLAMALAR (QATTIQLASHTIRILGAN)
# ==========================================

CAMERA_ID = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 360
MAX_PEOPLE = 3

SOUND_COOLDOWN = 2.0
REQUIRED_FRAMES = 3  # Tasdiqlash uchun kadrlar sonini yana 3 taga qaytaramiz (xato kamayadi)

MIN_VISIBILITY = 0.65  # Ishonchlilik darajasini oshiramiz (0.5 dan 0.65 ga)

# --- ANIQLASH SEZGIRLIGINI QATTIQLASHTIRISH ---
MIN_DEPTH_RATIO = 0.30     # Oldinga uzatilish masofasi yanada aniq bo'lishi shart (0.20 edi)
MAX_SIDE_RATIO = 0.60      # Yon tomonga og'ish chegarasi toraytirildi (1.0 edi) -> yoniga ko'tarolmaydi!
MAX_VERTICAL_RATIO = 0.80  # Vertikal og'ish ham cheklandi
MAX_ANGLE = 35             # Burchak toraytirildi (55 edi) -> faqat to'g'ri chiziqda o'tishi kerak

MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)

# Landmark raqamlari
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16


# ==========================================
# 2. ZERO-BUFFER KAMERA OQIMI (THREADING)
# ==========================================
class VideoStream:
    def __init__(self, src=0, width=640, height=360, fps=30):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.stream.set(cv2.CAP_PROP_FPS, fps)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        
        self.t = Thread(target=self.update, args=(), daemon=True)
        self.t.start()

    def update(self):
        while not self.stopped:
            if not self.ret:
                self.stop()
                break
            self.ret, self.frame = self.stream.read()

    def read(self):
        return self.frame

    def release(self):
        self.stopped = True
        self.stream.release()


# ==========================================
# 3. MODELNI YUKLASH
# ==========================================
def download_model():
    if os.path.exists(MODEL_PATH):
        print("Model tayyor.")
        return
    print("Model yuklanmoqda...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model yuklandi.")


# ==========================================
# 4. OVOZ (SMART AUDIO ENGINE)
# ==========================================
def play_ting_sound():
    try:
        sample_rate = 44100
        duration = 0.10
        frequency = 1200
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        sound = 0.3 * np.sin(2 * np.pi * frequency * t)
        sd.play(sound.astype(np.float32), sample_rate, blocking=False)
    except Exception as error:
        print("Ovoz xatosi:", error)


# ==========================================
# 5. KUCHAYTIRILGAN ANIQ FILTR (OLDINGA UZATILGAN QO'L)
# ==========================================
def is_hand_forward(landmarks, shoulder_id, elbow_id, wrist_id):
    shoulder = landmarks[shoulder_id]
    elbow = landmarks[elbow_id]
    wrist = landmarks[wrist_id]

    if (
        shoulder.visibility < MIN_VISIBILITY
        or elbow.visibility < MIN_VISIBILITY
        or wrist.visibility < MIN_VISIBILITY
    ):
        return False

    left_shoulder = landmarks[LEFT_SHOULDER]
    right_shoulder = landmarks[RIGHT_SHOULDER]

    shoulder_width = math.sqrt(
        (left_shoulder.x - right_shoulder.x) ** 2
        + (left_shoulder.y - right_shoulder.y) ** 2
    )

    if shoulder_width < 0.025:
        return False

    dx = wrist.x - shoulder.x
    dy = wrist.y - shoulder.y
    dz = shoulder.z - wrist.z  # Kamera tomon chuqurlik

    side_ratio = abs(dx) / shoulder_width
    vertical_ratio = abs(dy) / shoulder_width
    depth_ratio = dz / shoulder_width

    # 1. Chuqurlik sharti: qo'l aniq oldinga chiqqan bo'lishi shart
    if depth_ratio < MIN_DEPTH_RATIO:
        return False

    # 2. Yon tomonga og'ishni keskin cheklash (Faqat to'g'riga)
    if side_ratio > MAX_SIDE_RATIO:
        return False

    if vertical_ratio > MAX_VERTICAL_RATIO:
        return False

    # 3. Tirsak va bilak munosabati (orqada qolib ketmasligi uchun)
    elbow_depth = shoulder.z - elbow.z
    wrist_depth = elbow.z - wrist.z

    if elbow_depth < -0.01 or wrist_depth < -0.01:
        return False

    # 4. Vektor burchagini qat'iy tekshirish
    horizontal_distance = math.sqrt(dx ** 2 + dy ** 2)
    angle = math.degrees(
        math.atan2(horizontal_distance, max(abs(dz), 0.0001))
    )

    if angle > MAX_ANGLE:
        return False

    return True


# ==========================================
# 6. SKELETNI CHIZISH
# ==========================================
def draw_person(frame, landmarks):
    height, width = frame.shape[:2]
    connections = [
        (LEFT_SHOULDER, RIGHT_SHOULDER),
        (LEFT_SHOULDER, LEFT_ELBOW),
        (LEFT_ELBOW, LEFT_WRIST),
        (RIGHT_SHOULDER, RIGHT_ELBOW),
        (RIGHT_ELBOW, RIGHT_WRIST),
        (LEFT_SHOULDER, NOSE),
        (RIGHT_SHOULDER, NOSE)
    ]

    for start_id, end_id in connections:
        start = landmarks[start_id]
        end = landmarks[end_id]

        if start.visibility < 0.4 or end.visibility < 0.4:
            continue

        x1 = int(start.x * width)
        y1 = int(start.y * height)
        x2 = int(end.x * width)
        y2 = int(end.y * height)

        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    landmark_ids = [
        LEFT_SHOULDER, RIGHT_SHOULDER,
        LEFT_ELBOW, RIGHT_ELBOW,
        LEFT_WRIST, RIGHT_WRIST
    ]

    for landmark_id in landmark_ids:
        point = landmarks[landmark_id]
        if point.visibility < 0.4:
            continue
        x = int(point.x * width)
        y = int(point.y * height)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


# ==========================================
# 7. ASOSIY DASTUR
# ==========================================
def main():
    download_model()

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=MAX_PEOPLE,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    video_stream = VideoStream(src=CAMERA_ID, width=FRAME_WIDTH, height=FRAME_HEIGHT, fps=30)
    time.sleep(1.0)

    print("Yuqori aniqlikdagi Ultra-Fast Tizim ishga tushdi.")
    print("Chiqish uchun 'q' tugmasini bosing.")

    frame_counter = {}
    last_sound_time = 0
    start_time = time.monotonic()
    previous_timestamp = -1

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                frame = video_stream.read()
                if frame is None:
                    print("Kamera tasviri olinmadi.")
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int((time.monotonic() - start_time) * 1000)
                timestamp_ms = max(timestamp_ms, previous_timestamp + 1)
                previous_timestamp = timestamp_ms

                results = landmarker.detect_for_video(mp_image, timestamp_ms)

                detected_people = 0
                forward_detected = False
                active_people = set()

                if results.pose_landmarks:
                    for person_index, landmarks in enumerate(results.pose_landmarks):
                        detected_people += 1
                        active_people.add(person_index)

                        draw_person(frame, landmarks)

                        right_forward = is_hand_forward(
                            landmarks, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
                        )
                        left_forward = is_hand_forward(
                            landmarks, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
                        )

                        person_forward = right_forward or left_forward

                        if person_forward:
                            frame_counter[person_index] = frame_counter.get(person_index, 0) + 1
                        else:
                            frame_counter[person_index] = 0

                        # Ketma-ket 3 ta kadr davomida aniq to'g'riga uzatilgan bo'lsagina qabul qilamiz
                        if frame_counter[person_index] >= REQUIRED_FRAMES:
                            forward_detected = True
                            nose = landmarks[NOSE]
                            x = int(nose.x * width)
                            y = int(nose.y * height)

                            cv2.putText(
                                frame, "FORWARD HAND",
                                (x, max(y - 20, 25)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                            )

                for person_index in list(frame_counter.keys()):
                    if person_index not in active_people:
                        frame_counter[person_index] = 0

                current_time = time.monotonic()
                if forward_detected and (current_time - last_sound_time >= SOUND_COOLDOWN):
                    play_ting_sound()
                    last_sound_time = current_time

                cv2.putText(frame, f"People: {detected_people}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                if forward_detected:
                    status = "FORWARD HAND DETECTED"
                    color = (0, 0, 255)
                else:
                    status = "System is working (High Accuracy)..."
                    color = (0, 255, 0)

                cv2.putText(frame, status, (15, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                cv2.imshow("High Accuracy Forward Hand Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        video_stream.release()
        cv2.destroyAllWindows()
        print("Dastur to'xtatildi.")


if __name__ == "__main__":
    main()