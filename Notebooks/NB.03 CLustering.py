# NB 03: Team Clustering
import cv2
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

RAW_CSV = "Data/Intermediary/tracking_raw.csv"
VIDEO_PATH = "Videos/Partido_pruebaV3.mp4"
FINAL_CSV = "Data/Final/tracking_with_teams.csv"

df = pd.DataFrame(pd.read_csv(RAW_CSV))
cap = cv2.VideoCapture(VIDEO_PATH)
team_features = []
player_ids = df[df['class'] == 'player']['track_id'].unique()

# 1. Extraer colores representativos por cada ID
for p_id in player_ids:
    # Tomamos un frame donde aparezca el jugador
    row = df[df['track_id'] == p_id].iloc[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row['frame']))
    ret, frame = cap.read()
    
    if ret:
        # Recorte de torso (20% a 50% de la altura de la caja)
        x1, y1, x2, y2 = int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2'])
        crop = frame[y1 + int((y2-y1)*0.2) : y1 + int((y2-y1)*0.5), x1:x2]
        if crop.size > 0:
            avg_color = cv2.resize(crop, (1,1)).flatten()
            team_features.append(avg_color)
        else:
            team_features.append([0,0,0])

# 2. K-Means para separar Equipos (K=2 o K=3 si hay árbitro)
kmeans = KMeans(n_clusters=2, n_init=10)
teams = kmeans.fit_predict(team_features)
id_to_team = dict(zip(player_ids, teams))

# 3. Mapear al DataFrame
df['team'] = df['track_id'].map(id_to_team).fillna('ball')
df.to_csv(FINAL_CSV, index=False)
print("✅ Equipos asignados mediante Clustering K-Means.")