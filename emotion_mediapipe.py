import cv2
import mediapipe as mp
import numpy as np
import os
from PIL import Image, ImageSequence

# ================= MediaPipe =================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

# ================= GIF Utils =================
def load_gif(path):
    gif = Image.open(path)
    return [frame.convert("RGBA") for frame in ImageSequence.Iterator(gif)]

def overlay_rgba(bg, fg, x, y, alpha):
    h, w = fg.shape[:2]
    a = (fg[:, :, 3] / 255.0) * alpha
    for c in range(3):
        bg[y:y+h, x:x+w, c] = a * fg[:, :, c] + (1 - a) * bg[y:y+h, x:x+w, c]
    return bg

# ================= Expression → GIF =================
GIF_FILES = {
    "Tongue Out": "freaky 2.gif",
    "Side Eye": "side_eye.gif",
    "Smirk": "Smirk.gif"
}
GIF_DIR = "gifs"

# ================= Expression Detection =================
def detect_expression(lm):
    upper, lower = lm[13], lm[14]
    mouth_open = abs(upper.y - lower.y)
    mouth_tilt = abs(lm[61].y - lm[291].y)
    eye_shift = abs(lm[468].x - lm[33].x)

    if mouth_open > 0.11 and lower.y > upper.y + 0.035:
        return "Tongue Out"
    if eye_shift < 0.008:
        return "Side Eye"
    if mouth_tilt > 0.025:
        return "Smirk"
    return "Neutral"

# ================= Animation State =================
active_expression = None
gif_frames = []
gif_index = 0
gif_alpha = 0.0
gif_scale = 0.8
gif_timer = 0

# 🔥 FAST SETTINGS (NO STICKING)
MAX_GIF_FRAMES = 20      # ~0.6 sec
FADE_IN = 0.25
FADE_OUT = 0.30
SCALE_IN = 0.20

resized_frames = []

# ================= Main Loop =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (960, 540))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    detected = "Neutral"
    face_box = None

    if result.multi_face_landmarks:
        lm = result.multi_face_landmarks[0].landmark
        h, w, _ = frame.shape
        xs = [int(p.x * w) for p in lm]
        ys = [int(p.y * h) for p in lm]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        face_box = (x1, y1, x2, y2)

        cv2.rectangle(frame, (x1-10, y1-10), (x2+10, y2+10), (0,255,0), 2)
        detected = detect_expression(lm)

    # ===== Trigger GIF (only once per expression) =====
    if detected in GIF_FILES and detected != active_expression:
        active_expression = detected
        gif_frames = load_gif(os.path.join(GIF_DIR, GIF_FILES[detected]))
        gif_index = 0
        gif_alpha = 0.0
        gif_scale = 0.8
        gif_timer = 0
        resized_frames = []

    # ===== Animate GIF =====
    if active_expression:
        gif_timer += 1
        gif_alpha = min(1.0, gif_alpha + FADE_IN)
        gif_scale = min(1.0, gif_scale + SCALE_IN)

        if gif_timer >= MAX_GIF_FRAMES:
            gif_alpha -= FADE_OUT
            if gif_alpha <= 0:
                active_expression = None
                gif_frames = []

    # ===== Draw GIF =====
    if gif_frames and face_box and gif_alpha > 0:
        x1, y1, x2, y2 = face_box
        face_w = x2 - x1
        size = int(face_w * 1.3 * gif_scale)

        if not resized_frames or resized_frames[0].size[0] != size:
            resized_frames = [f.resize((size, size)) for f in gif_frames]

        gif = np.array(resized_frames[gif_index])
        gif_index = (gif_index + 1) % len(resized_frames)

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x = max(0, cx - size // 2)
        y = max(0, cy - size // 2)

        if x + size < frame.shape[1] and y + size < frame.shape[0]:
            frame = overlay_rgba(frame, gif, x, y, gif_alpha)

    # ===== UI (LOCKED) =====
    cv2.rectangle(frame, (0, 0), (960, 80), (25, 25, 25), -1)
    cv2.putText(frame, "Expression → Meme Reaction",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255,255,255), 2)
    cv2.putText(frame, f"Detected: {detected}",
                (650, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0,255,255), 2)

    cv2.imshow("Expression Meme System", frame)
    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()






