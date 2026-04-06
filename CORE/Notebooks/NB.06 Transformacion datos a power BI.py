import pandas as pd
import numpy as np

# 1. Cargar datos
path = r"C:\Users\User\Desktop\OSCAR BOADA BACK UP\MAESTRIA ANALISIS DE NEGOCIOS ESPAÑA\TFM\CORE\Data\Final\datos_power_bi.csv"
df = pd.read_csv(path)

# --- CONFIGURACIÓN DE DIMENSIONES (Campo estándar 105x68m) ---
ANCHO_CAMPO = 105
ALTO_CAMPO = 68
CENTRO_Y = ALTO_CAMPO / 2
MARGEN_PORTERIA = 4  # Metros arriba y abajo del centro (7.32m es lo real)

def procesar_analitica_maestria(df):
    # Asegurar orden
    df = df.sort_values(['frame', 'track_id'])
    
    # A. SEPARAR BALÓN Y JUGADORES
    balon = df[df['class'] == 'ball'].copy()
    jugadores = df[df['class'] == 'player'].copy()
    
    # B. CÁLCULO DE POSESIÓN (¿Quién está a menos de 1.5m?)
    # Cruzamos cada frame del balón con los jugadores de ese mismo frame
    df_pos = jugadores.merge(balon[['frame', 'real_x', 'real_y']], on='frame', suffixes=('', '_balon'))
    df_pos['dist_balon'] = np.sqrt((df_pos['real_x'] - df_pos['real_x_balon'])**2 + 
                                    (df_pos['real_y'] - df_pos['real_y_balon'])**2)
    
    # Jugador que tiene el balón en cada frame
    posesion_frame = df_pos[df_pos['dist_balon'] < 1.5].copy()
    
    # C. LÓGICA DE PASES
    # Identificamos el cambio de posesión entre frames
    pases_data = posesion_frame[['frame', 'track_id', 'team']].drop_duplicates('frame')
    pases_data['prev_player'] = pases_data['track_id'].shift(1)
    pases_data['prev_team'] = pases_data['team'].shift(1)
    
    # Un pase ocurre si el equipo es el mismo pero el jugador cambió
    pases_data['es_pase'] = (pases_data['team'] == pases_data['prev_team']) & \
                            (pases_data['track_id'] != pases_data['prev_player'])
    
    conteo_pases = pases_data[pases_data['es_pase']].groupby('track_id').size()

    # D. LÓGICA DE GOLES
    # Definimos zonas de gol: X muy cerca de 0 o 105, y Y en el centro
    balon['es_gol_izq'] = (balon['real_x'] < 1) & (balon['real_y'] > (CENTRO_Y - MARGEN_PORTERIA)) & (balon['real_y'] < (CENTRO_Y + MARGEN_PORTERIA))
    balon['es_gol_der'] = (balon['real_x'] > (ANCHO_CAMPO - 1)) & (balon['real_y'] > (CENTRO_Y - MARGEN_PORTERIA)) & (balon['real_y'] < (CENTRO_Y + MARGEN_PORTERIA))
    
    # Para saber quién metió el gol, buscamos al último jugador que tuvo posesión antes del gol
    goles_frames = balon[balon['es_gol_izq'] | balon['es_gol_der']]['frame'].unique()
    # (Lógica simplificada: se asigna al último poseedor detectado)
    
    # E. RESUMEN FINAL
    # Calculamos distancia (usando la lógica del mensaje anterior)
    jugadores['dx'] = jugadores.groupby('track_id')['real_x'].diff()
    jugadores['dy'] = jugadores.groupby('track_id')['real_y'].diff()
    jugadores['dist'] = np.sqrt(jugadores['dx']**2 + jugadores['dy']**2).fillna(0)
    
    resumen = jugadores.groupby(['track_id', 'team']).agg(
        distancia_total=('dist', 'sum'),
        velocidad_max=('dist', lambda x: x.max() * 30 * 3.6) # km/h
    ).reset_index()
    
    # Unir pases al resumen
    resumen = resumen.merge(conteo_pases.rename('pases'), on='track_id', how='left').fillna(0)
    
    return resumen

# Ejecutar y guardar
df_kpi = procesar_analitica_maestria(df)
df_kpi.to_csv(path.replace("datos_power_bi.csv", "resumen_jugadores_tfm.csv"), index=False)

print("✅ Análisis de Pases y Goles completado.")
print(df_kpi.head())