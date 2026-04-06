from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import shutil, os, subprocess, io
import numpy as np
import pandas as pd
import cv2

app = FastAPI()

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ==========================================================
# RUTAS ABSOLUTAS
# ==========================================================
BASE_DIR    = r"C:\Users\User\Desktop\OSCAR BOADA BACK UP\MAESTRIA ANALISIS DE NEGOCIOS ESPAÑA\TFM"
STATIC_DIR  = os.path.join(BASE_DIR, "CORE", "Static")
VIDEOS_DIR  = os.path.join(BASE_DIR, "Videos")
DATA_DIR    = os.path.join(BASE_DIR, "DATA", "Final")
CSV_PATH    = os.path.join(DATA_DIR, "datos_power_bi.csv")
LOG_PATH    = os.path.join(DATA_DIR, "progreso.txt")
SCRIPT_PATH = os.path.join(BASE_DIR, "CORE", "Analisis_futbol.py")
CUR_VIDEO   = os.path.join(BASE_DIR, "DATA", "current_video.txt")

os.makedirs(VIDEOS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# ==========================================================
# RUTA PRINCIPAL (CARGA LA PÁGINA WEB)
# ==========================================================
@app.get("/")
async def read_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

def get_current_video():
    if os.path.exists(CUR_VIDEO):
        with open(CUR_VIDEO) as f:
            path = f.read().strip()
        if os.path.exists(path): return path
    videos = [f for f in os.listdir(VIDEOS_DIR) if f.endswith((".mp4", ".avi", ".mov"))]
    return os.path.join(VIDEOS_DIR, videos[0]) if videos else None

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    dest = os.path.join(VIDEOS_DIR, file.filename)
    with open(dest, "wb") as buf: shutil.copyfileobj(file.file, buf)
    with open(CUR_VIDEO, "w") as f: f.write(dest)

    for path in [CSV_PATH, LOG_PATH]:
        if os.path.exists(path): os.remove(path)

    cap = cv2.VideoCapture(dest)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    return {
        "message": f"Video '{file.filename}' subido.",
        "duracion_min": round(total / fps / 60, 1),
        "fps": fps, "resolucion": f"{w}x{h}", "frames": total
    }

def ejecutar_script():
    subprocess.run(["python", SCRIPT_PATH, "--video", get_current_video()], check=True)

@app.post("/run-analysis")
async def run_analysis(background_tasks: BackgroundTasks):
    if not get_current_video(): return JSONResponse({"error": "Sube un video primero."}, status_code=400)
    for path in [CSV_PATH, LOG_PATH]:
        if os.path.exists(path): os.remove(path)
    background_tasks.add_task(ejecutar_script)
    return {"message": "Análisis iniciado en segundo plano."}

@app.get("/analysis-progress")
async def analysis_progress():
    if os.path.exists(CSV_PATH): return {"pct": 100, "msg": "Completado", "ready": True}
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH) as f: parts = f.read().strip().split("|", 1)
            return {"pct": int(parts[0]) if parts[0].isdigit() else 0, "msg": parts[1] if len(parts)>1 else "", "ready": False}
        except: pass
    return {"pct": 0, "msg": "Esperando...", "ready": False}

@app.get("/api/stats")
async def get_stats():
    if not os.path.exists(CSV_PATH): return JSONResponse([])
    df = pd.read_csv(CSV_PATH)
    players = []
    for track_id, group in df[df["class"] == "player"].groupby("track_id"):
        vel_max = round(float(group["velocidad_kmh"].max()), 1) if "velocidad_kmh" in group.columns else 0.0
        coords = group[["real_x", "real_y"]].values
        distancia = round(float(np.sum(np.sqrt((np.diff(coords, axis=0)**2).sum(axis=1)))), 0)
        players.append({
            "track_id": int(track_id), "team": group["team"].iloc[0],
            "distancia_total": distancia, "velocidad_max": vel_max,
        })
    return JSONResponse(sorted(players, key=lambda x: x["distancia_total"], reverse=True))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)