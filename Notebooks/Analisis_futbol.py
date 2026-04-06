import cv2
import os
import sys
import pandas as pd
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans

# ==========================================================
# 1. CONFIGURACIÓN DE RUTAS (CORRECCIÓN TOTAL)
# ==========================================================

# Definimos la base del proyecto (donde están Videos, Models, Data)
# Según tu estructura, es un nivel arriba de donde está este script
BASE_DIR = r"C:\Users\User\Desktop\OSCAR BOADA BACK UP\MAESTRIA ANALISIS DE NEGOCIOS ESPAÑA\TFM\CORE"

# Definimos las rutas hijas asegurándonos de que apunten a la carpeta correcta
MODEL_PATH = os.path.join(BASE_DIR, "Models", "best (4).pt")
VIDEO_PATH = os.path.join(BASE_DIR, "Videos", "Partido_pruebaV3.mp4")
OUTPUT_DIR = os.path.join(BASE_DIR, "Data", "Final")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "datos_power_bi.csv")

# --- BLOQUE DE VERIFICACIÓN CRÍTICA ---
print("-" * 60)
print(f"📂 DIRECTORIO BASE: {BASE_DIR}")
print(f"🔍 BUSCANDO MODELO EN: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    print("❌ ERROR CRÍTICO: El archivo del modelo NO existe.")
    # Intentamos listar qué hay en la carpeta para darte la solución
    if os.path.exists(os.path.join(BASE_DIR, "Models")):
        print(f"📂 Contenido real de Models: {os.listdir(os.path.join(BASE_DIR, 'Models'))}")
    sys.exit()

if not os.path.exists(VIDEO_PATH):
    print(f"❌ ERROR CRÍTICO: El video no existe en: {VIDEO_PATH}")
    sys.exit()

print(f"✅ CONEXIÓN EXITOSA: Modelo y Video encontrados.")
print("-" * 60)

# Crear carpeta de salida si no existe
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# 2. HOMOGRAFÍA (CALIBRACIÓN MÉTRICA)
# ==========================================================
# Transforma coordenadas de píxeles a metros (campo 105x68)
src_pts = np.array([[435, 243], [589, 243], [245, 650], [890, 650]]) 
dst_pts = np.array([[0, 0], [105, 0], [0, 68], [105, 68]])
H, _ = cv2.findHomography(src_pts, dst_pts)

def transform_to_meters(x, y):
    p = np.array([x, y, 1.0])
    uvw = H @ p
    if uvw[2] == 0: return 0, 0
    return uvw[0]/uvw[2], uvw[1]/uvw[2]

# ==========================================================
# 3. EJECUCIÓN DEL PIPELINE (TRACKING + MÉTRICAS)
# ==========================================================
print("🚀 Cargando Red Neuronal...")
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)
all_data = []
frame_idx = 0

print("🎬 Procesando video frame a frame...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Inferencia con ByteTrack persistente
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().numpy()
        clss = results[0].boxes.cls.int().cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, clss):
            # Coordenada base (pies del jugador)
            px_x = (box[0] + box[2]) / 2
            px_y = box[3]
            
            # Convertir a metros
            m_x, m_y = transform_to_meters(px_x, px_y)
            
            name = model.names[cls]
            all_data.append({
                'frame': frame_idx,
                'track_id': int(track_id),
                'class': name,
                'real_x': round(m_x, 2),
                'real_y': round(m_y, 2),
                'team': f"Equipo_{int(track_id) % 2}" if name == 'player' else 'ball'
            })
    
    frame_idx += 1
    if frame_idx % 100 == 0:
        print(f"📈 Progreso: {frame_idx} frames procesados...")

cap.release()

# ==========================================================
# 4. EXPORTACIÓN FINAL PARA POWER BI
# ==========================================================
df = pd.DataFrame(all_data)

# Asegurar que el balón no tenga saltos (interpolación lineal)
ball_mask = df['class'] == 'ball'
if ball_mask.any():
    df.loc[ball_mask, ['real_x', 'real_y']] = df.loc[ball_mask, ['real_x', 'real_y']].interpolate().bfill().ffill()

df.to_csv(OUTPUT_CSV, index=False)

print("-" * 60)
print(f"🎉 ¡PROCESO FINALIZADO CON ÉXITO!")
print(f"📊 ARCHIVO GENERADO: {OUTPUT_CSV}")
print(f"👉 Importa este CSV en Power BI para tus visualizaciones.")
print("-" * 60)