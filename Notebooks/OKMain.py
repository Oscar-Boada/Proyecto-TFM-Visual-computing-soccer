import cv2
import os
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans
import pandas as pd

def get_player_team_color(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    torso_y1 = y1 + int((y2 - y1) * 0.2)
    torso_y2 = y1 + int((y2 - y1) * 0.5)
    crop = frame[torso_y1:torso_y2, x1:x2]
    if crop.size == 0: return None
    crop_small = cv2.resize(crop, (20, 20))
    pixels = crop_small.reshape(-1, 3)
    kmeans = KMeans(n_clusters=1, n_init=1)
    kmeans.fit(pixels)
    return kmeans.cluster_centers_[0]

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "Models", "best (4).pt")
    video_path = os.path.join(base_dir, "Videos", "Partido_pruebaV3.mp4")
    output_csv = os.path.join(base_dir, "Resultados", "tracking_data.csv")
    
    # Crear carpeta de resultados si no existe
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    model = YOLO(model_path)
    id_player = next((k for k, v in model.names.items() if v.lower() == 'player'), None)
    id_ball = next((k for k, v in model.names.items() if v.lower() == 'ball'), None)

    cap = cv2.VideoCapture(video_path)
    all_data = [] # Aquí guardaremos diccionarios para el CSV final
    team_assignments = {}

    print(f"🚀 Iniciando análisis masivo... Los datos se guardarán en: {output_csv}")
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Inferencia optimizada
        results = model.track(frame, persist=True, conf=0.10, iou=0.5, tracker="bytetrack.yaml", verbose=False)
        
        # Registrar el frame aunque no haya detecciones
        found_ball = False
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            clss = results[0].boxes.cls.int().cpu().numpy()
            ids = results[0].boxes.id.int().cpu().numpy()

            for box, track_id, cls in zip(boxes, ids, clss):
                if cls == id_player:
                    # Lógica de equipo
                    if track_id not in team_assignments:
                        color = get_player_team_color(frame, box)
                        if color is not None: team_assignments[track_id] = color
                    
                    # Guardar datos del jugador
                    all_data.append({
                        'frame': frame_idx,
                        'type': 'player',
                        'track_id': track_id,
                        'x_center': (box[0] + box[2]) / 2,
                        'y_center': (box[1] + box[3]) / 2,
                        'team': str(team_assignments.get(track_id, "Unknown"))
                    })
                
                elif cls == id_ball:
                    found_ball = True
                    all_data.append({
                        'frame': frame_idx,
                        'type': 'ball',
                        'track_id': 0,
                        'x_center': (box[0] + box[2]) / 2,
                        'y_center': (box[1] + box[3]) / 2,
                        'team': 'none'
                    })

        # Si no encontramos el balón en este frame, lo marcamos como None para interpolar luego
        if not found_ball:
            all_data.append({'frame': frame_idx, 'type': 'ball', 'track_id': 0, 'x_center': None, 'y_center': None, 'team': 'none'})

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"✅ Procesados {frame_idx} frames...")

    cap.release()

    # --- GUARDAR Y PROCESAR CON PANDAS ---
    df = pd.DataFrame(all_data)
    
    # Separar el balón para interpolar solo sus posiciones
    df_ball = df[df['type'] == 'ball'].copy()
    df_ball[['x_center', 'y_center']] = df_ball[['x_center', 'y_center']].interpolate(method='linear')
    df_ball = df_ball.bfill().ffill() # Asegurar que no queden Nones al inicio o fin

    # Unir de nuevo con los datos de los jugadores
    df_final = pd.concat([df[df['type'] == 'player'], df_ball])
    df_final.sort_values(by=['frame'], inplace=True)
    
    # Exportar a CSV
    df_final.to_csv(output_csv, index=False)
    print(f"🎉 ¡Hecho! Archivo guardado con éxito. Ya puedes importarlo en Power BI.")

if __name__ == "__main__":
    main()