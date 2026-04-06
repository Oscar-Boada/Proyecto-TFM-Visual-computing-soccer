# NB 04: Homography
import pandas as pd
import numpy as np

# Puntos de ejemplo (debes ajustarlos a tu video)
# [x, y] en video -> [X, Y] en metros (campo 105x68)
src_pts = np.array([[435, 243], [589, 243], [245, 650], [890, 650]]) 
dst_pts = np.array([[0, 0], [105, 0], [0, 68], [105, 68]])

H, _ = cv2.findHomography(src_pts, dst_pts)

def transform_points(x, y):
    p = np.array([x, y, 1.0])
    uvw = H @ p
    return uvw[0]/uvw[2], uvw[1]/uvw[2]

df = pd.read_csv("Data/Final/tracking_with_teams.csv")
df[['real_x', 'real_y']] = df.apply(lambda r: transform_points(r['feet_x'], r['feet_y']), axis=1, result_type='expand')
df.to_csv("Data/Final/tracking_final_metrics.csv", index=False)
print("✅ Coordenadas transformadas a metros.")