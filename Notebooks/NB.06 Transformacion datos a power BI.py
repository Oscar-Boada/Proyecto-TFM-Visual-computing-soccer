import pandas as pd
import numpy as np

# 1. Cargar tus datos (Asegúrate de que la ruta sea la correcta)
input_path = r"C:\Users\User\Desktop\OSCAR BOADA BACK UP\MAESTRIA ANALISIS DE NEGOCIOS ESPAÑA\TFM\CORE\Data\Final\datos_power_bi.csv"
df = pd.read_csv(input_path)

# Parámetros de configuración
FPS = 30  # Cuadros por segundo de tu video
VENTANA_SUAVIZADO = 5 # Frames para suavizar el movimiento

def calcular_kpis_deportivos(df):
    # Ordenar por jugador y frame para que el cálculo sea secuencial
    df = df.sort_values(by=['track_id', 'frame'])

    # A. CÁLCULO DE DESPLAZAMIENTO (Distancia Euclidiana)
    # Calculamos la diferencia de posición entre el frame actual y el anterior por cada jugador
    df['dx'] = df.groupby('track_id')['real_x'].diff()
    df['dy'] = df.groupby('track_id')['real_y'].diff()
    
    # Distancia en metros por cada intervalo de frame
    df['distancia_tramo'] = np.sqrt(df['dx']**2 + df['dy']**2)
    
    # B. SUAVIZADO (Para evitar velocidades irreales por error de detección)
    df['distancia_suave'] = df.groupby('track_id')['distancia_tramo'].transform(
        lambda x: x.rolling(window=VENTANA_SUAVIZADO, min_periods=1).mean()
    )

    # C. CÁLCULO DE VELOCIDAD (metros/segundo -> km/h)
    # Velocidad = distancia / tiempo (tiempo = 1/FPS)
    df['velocidad_kmh'] = df['distancia_suave'] * FPS * 3.6

    # D. DETECCIÓN DE POSESIÓN (Lógica simple de proximidad)
    # Si el balón está a menos de 1.5 metros de un jugador, ese jugador tiene la posesión
    # Necesitamos separar el balón para comparar
    balon_coords = df[df['class'] == 'ball'][['frame', 'real_x', 'real_y']]
    df = df.merge(balon_coords, on='frame', suffixes=('', '_balon'), how='left')
    
    df['dist_al_balon'] = np.sqrt(
        (df['real_x'] - df['real_x_balon'])**2 + (df['real_y'] - df['real_y_balon'])**2
    )
    df['tiene_posesion'] = df['dist_al_balon'] < 1.5 # Umbral de 1.5 metros

    # E. RESUMEN FINAL POR JUGADOR (Para Power BI)
    resumen = df[df['class'] == 'player'].groupby(['track_id', 'team']).agg(
        distancia_total_m=('distancia_tramo', 'sum'),
        velocidad_max_kmh=('velocidad_kmh', 'max'),
        velocidad_media_kmh=('velocidad_kmh', 'mean'),
        tiempo_posesion_seg=('tiene_posesion', lambda x: x.sum() / FPS)
    ).reset_index()

    return df, resumen

# Ejecutar proceso
df_detallado, df_resumen = calcular_kpis_deportivos(df)

# Guardar archivos procesados
df_detallado.to_csv(input_path.replace(".csv", "_procesado.csv"), index=False)
df_resumen.to_csv(input_path.replace(".csv", "_resumen_kpi.csv"), index=False)

print("✅ KPIs calculados con éxito.")
print(f"📊 Resumen generado: {len(df_resumen)} jugadores analizados.")