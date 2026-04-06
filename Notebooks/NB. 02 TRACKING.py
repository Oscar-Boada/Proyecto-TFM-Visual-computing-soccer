# NB 02: Detection & Tracking
import cv2
import pandas as pd
from ultralytics import YOLO

MODEL_PATH = "Models/best.pt"
VIDEO_PATH = "Videos/Partido_pruebaV3.mp4"
OUTPUT_RAW_CSV = "Data/Intermediary/tracking_raw.csv"

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)
all_data = []
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Tracker persistente (ByteTrack)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().numpy()
        clss = results[0].boxes.cls.int().cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, clss):
            all_data.append({
                'frame': frame_idx,
                'track_id': track_id,
                'class': model.names[cls],
                'x1': box[0], 'y1': box[1], 'x2': box[2], 'y2': box[3],
                'feet_x': (box[0] + box[2]) / 2,
                'feet_y': box[3]  # Punto base para Homografía
            })
    
    frame_idx += 1
    if frame_idx % 100 == 0: print(f"Procesados {frame_idx} frames...")

cap.release()
df = pd.DataFrame(all_data)
# Interpolar balón (opcional aquí o en NB 04)
df.to_csv(OUTPUT_RAW_CSV, index=False)
print(f"✅ Tracking crudo guardado en {OUTPUT_RAW_CSV}")