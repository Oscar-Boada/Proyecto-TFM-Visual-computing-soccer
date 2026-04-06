from fastapi import FastAPI, UploadFile, File, BackgroundTasks
import shutil
import os
# Importas tus funciones de los notebooks/scripts anteriores
# from core.processor import procesar_video_completo 

app = FastAPI()

@app.post("/upload-video/")
async def upload_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    # 1. Guardar el video que sube el usuario
    input_path = f"Videos/{file.filename}"
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # 2. Lanzar el análisis en segundo plano (para no bloquear la API)
    background_tasks.add_task(ejecutar_pipeline_completo, input_path)
    
    return {"message": "Video recibido. El análisis ha comenzado en segundo plano.", "file": file.filename}

@app.get("/get-results/{video_id}")
async def get_results(video_id: str):
    # 3. Endpoint para que el Frontend (HTML) descargue el CSV de KPIs
    csv_path = f"Data/Final/resumen_{video_id}.csv"
    if os.path.exists(csv_path):
        return FileResponse(csv_path)
    return {"status": "Procesando..."}