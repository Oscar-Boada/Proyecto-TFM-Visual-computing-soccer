import cv2
import os
import sys
import argparse
import pandas as pd
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans

# ==========================================================
# 1. CONFIGURACIÓN
# ==========================================================
BASE_DIR   = r"C:\Users\User\Desktop\OSCAR BOADA BACK UP\MAESTRIA ANALISIS DE NEGOCIOS ESPAÑA\TFM"
MODEL_PATH = os.path.join(BASE_DIR, "Models", "best.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "DATA", "Final")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "datos_power_bi.csv")
LOG_PATH   = os.path.join(OUTPUT_DIR, "progreso.txt")

parser = argparse.ArgumentParser()
parser.add_argument("--video", default=os.path.join(BASE_DIR, "Videos", "Partido_pruebaV5.mp4"))
args = parser.parse_args()
VIDEO_PATH = args.video

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH) or not os.path.exists(VIDEO_PATH):
    print("❌ ERROR: Modelo o Video no encontrado.")
    sys.exit()

def guardar_progreso(pct, msg=""):
    with open(LOG_PATH, "w") as f: f.write(f"{pct}|{msg}")

cap_info = cv2.VideoCapture(VIDEO_PATH)
V_WIDTH  = cap_info.get(cv2.CAP_PROP_FRAME_WIDTH)
V_HEIGHT = cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT)
FPS      = cap_info.get(cv2.CAP_PROP_FPS) or 30.0
TOTAL    = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
cap_info.release()

# CORRECCIÓN VITAL: Una toma de VEO muestra aprox 40m de ancho, no los 105m enteros.
METROS_VISIBLES_X = 40.0 
METROS_VISIBLES_Y = 30.0 

def transform_to_meters(px_x, px_y):
    m_x = (px_x / V_WIDTH) * METROS_VISIBLES_X
    m_y = (px_y / V_HEIGHT) * METROS_VISIBLES_Y
    return round(m_x, 2), round(m_y, 2)

def get_dominant_color(frame, x1, y1, x2, y2):
    torso = frame[y1 + int((y2-y1) * 0.1) : y1 + int((y2-y1) * 0.45), x1:x2]
    if torso.size < 30: return None
    pixels = cv2.cvtColor(torso, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    if len(pixels) < 10: return None
    km = KMeans(n_clusters=2, n_init=3, random_state=0).fit(pixels)
    return km.cluster_centers_[np.argmax(np.bincount(km.labels_))]

# ==========================================================
# 2. PIPELINE: TRACKING LIBERADO
# ==========================================================
model = YOLO(MODEL_PATH)
guardar_progreso(0, "Iniciando análisis estabilizado...")

cap = cv2.VideoCapture(VIDEO_PATH)
all_data = []
colores_id = {}
frame_idx = 0

prev_gray = None
acumulado_dx, acumulado_dy = 0.0, 0.0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame_idx += 1

    # Compensación de cámara
    gray_float = np.float32(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if prev_gray is not None:
        shift, _ = cv2.phaseCorrelate(prev_gray, gray_float)
        if abs(shift[0]) < 50 and abs(shift[1]) < 50:
            acumulado_dx += shift[0]
            acumulado_dy += shift[1]
    prev_gray = gray_float

    # CORRECCIÓN: conf=0.10. Dejamos que ByteTrack haga su magia y no borramos cajas.
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.10, verbose=False)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.int().cpu().numpy()
        clss  = results[0].boxes.cls.int().cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, clss):
            name = model.names[cls]
            if name != "player" and name != "ball": continue

            if name == "player" and track_id not in colores_id:
                color = get_dominant_color(frame, int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                if color is not None: colores_id[track_id] = color

            px_x = ((box[0] + box[2]) / 2) - acumulado_dx
            px_y = box[3] - acumulado_dy
            m_x, m_y = transform_to_meters(px_x, px_y)

            all_data.append({
                "frame": frame_idx, "track_id": int(track_id), "class": name,
                "real_x": m_x, "real_y": m_y
            })

    if frame_idx % 100 == 0:
        pct = round(frame_idx / TOTAL * 100) if TOTAL > 0 else 0
        guardar_progreso(pct, f"Analizando: {frame_idx}/{TOTAL} frames ({pct}%)")

cap.release()

# ==========================================================
# 3. MATEMÁTICA Y SUAVIZADO ESTADÍSTICO
# ==========================================================
guardar_progreso(90, "Calculando velocidades realistas...")
df = pd.DataFrame(all_data)

if len(colores_id) > 1:
    ids_lista = list(colores_id.keys())
    colores_arr = np.array([colores_id[i] for i in ids_lista])
    etiquetas = KMeans(n_clusters=2, n_init=5, random_state=42).fit_predict(colores_arr)
    mapa_equipos = {ids_lista[i]: f"Equipo_{etiquetas[i]}" for i in range(len(ids_lista))}
    df['team'] = df.apply(lambda r: mapa_equipos.get(r['track_id'], 'Desc') if r['class'] == 'player' else 'ball', axis=1)
else:
    df['team'] = "Desc"

# Suavizado de posiciones (elimina el temblor de la caja)
window = int(FPS) # 1 segundo
df["x_smooth"] = df.groupby("track_id")["real_x"].transform(lambda x: x.rolling(window, min_periods=1, center=True).mean())
df["y_smooth"] = df.groupby("track_id")["real_y"].transform(lambda x: x.rolling(window, min_periods=1, center=True).mean())

# Cálculo de velocidad estricto sobre 1 segundo
df["dx_1s"] = df.groupby("track_id")["x_smooth"].diff(window).fillna(0)
df["dy_1s"] = df.groupby("track_id")["y_smooth"].diff(window).fillna(0)
df["dist_1s"] = np.sqrt(df["dx_1s"]**2 + df["dy_1s"]**2) # metros por segundo
df["velocidad_kmh"] = (df["dist_1s"] * 3.6)

# CORRECCIÓN: Filtro de Mediana. Elimina "picos" irreales de un solo frame.
df["velocidad_kmh"] = df.groupby("track_id")["velocidad_kmh"].transform(lambda x: x.rolling(3, center=True).median()).fillna(0).round(2)

df.loc[df["velocidad_kmh"] > 35, "velocidad_kmh"] = 35.0

df = df.drop(columns=["x_smooth","y_smooth","dx_1s","dy_1s","dist_1s"], errors="ignore")
df.to_csv(OUTPUT_CSV, index=False)
guardar_progreso(100, "Completado")