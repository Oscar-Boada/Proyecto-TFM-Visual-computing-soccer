# NB 01: Data Preparation
import os
from ultralytics import YOLO

# 1. Configurar Rutas
VIDEO_PATH = "Videos/Partido_pruebaV3.mp4"
MODEL_PATH = "Models/best.pt"

# 2. Verificar existencia
if not os.path.exists(VIDEO_PATH):
    print("❌ Error: Video no encontrado.")
if not os.path.exists(MODEL_PATH):
    print("⚠️ Aviso: Modelo no encontrado. Asegúrate de subirlo a la carpeta Models.")

# 3. Cargar modelo para validar
model = YOLO(MODEL_PATH)
print(f"✅ Modelo cargado con clases: {model.names}")