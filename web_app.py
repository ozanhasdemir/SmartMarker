from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
import shutil
import os
import time
from typing import List
from dotenv import load_dotenv

from image_utils import ImageAnalyzer
from ai_selector import AISelector

# Setup
load_dotenv()
app = FastAPI(title="SmartMarker UI")

# Directories
STATIC_DIR = "static"
TEMPLATES_DIR = "templates"
IMAGES_DIR = "images"
WATERMARKS_DIR = "watermarks"
OUTPUT_DIR = "output"

for d in [STATIC_DIR, TEMPLATES_DIR, IMAGES_DIR, WATERMARKS_DIR, OUTPUT_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Initialize AI
openrouter_key = os.getenv("OPENROUTER_API_KEY")
groq_key = os.getenv("GROQ_API_KEY")
ai = AISelector(openrouter_key=openrouter_key, groq_key=groq_key)

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_files(images: List[UploadFile] = File(...), watermarks: List[UploadFile] = File(...)):
    # Save Uploaded Files
    saved_images = []
    saved_watermarks = []

    # Clear previous processing? Maybe optional. For now appending.
    
    for img in images:
        if img.filename:
            path = os.path.join(IMAGES_DIR, img.filename)
            with open(path, "wb") as buffer:
                shutil.copyfileobj(img.file, buffer)
            saved_images.append(img.filename)

    for wm in watermarks:
        if wm.filename:
            path = os.path.join(WATERMARKS_DIR, wm.filename)
            with open(path, "wb") as buffer:
                shutil.copyfileobj(wm.file, buffer)
            saved_watermarks.append(wm.filename)

    return JSONResponse({"status": "success", "images": len(saved_images), "watermarks": len(saved_watermarks)})

@app.post("/process")
async def process_images():
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    watermark_files = [f for f in os.listdir(WATERMARKS_DIR) if f.lower().endswith(('.png'))]
    
    results = []
    
    for img_file in image_files:
        input_path = os.path.join(IMAGES_DIR, img_file)
        output_path = os.path.join(OUTPUT_DIR, img_file)
        
        # 1. Analyze
        meta = ImageAnalyzer.analyze(input_path)
        if not meta['valid']:
            results.append({"file": img_file, "status": "error", "message": meta.get('error')})
            continue

        # 2. Decide
        decision = ai.decide_watermark(meta, watermark_files)
        
        # 3. Apply
        wm_file = decision.get('watermark')
        pos = decision.get('position', 'bottom_right')
        scale = decision.get('scale', 0.15)
        
        if 'error' in decision or not wm_file:
             # Should be handled by fallback now, but just in case
             results.append({"file": img_file, "status": "error", "message": decision.get('error', 'Unknown Error')})
             continue

        wm_path = os.path.join(WATERMARKS_DIR, wm_file)
        success = ImageAnalyzer.apply_watermark(input_path, wm_path, output_path, pos, scale)
        
        if success:
             results.append({
                 "file": img_file,
                 "status": "success",
                 "watermark": wm_file,
                 "position": pos,
                 "model": decision.get('model_used'),
                 "output_url": f"/output/{img_file}"
             })
        else:
             results.append({"file": img_file, "status": "error", "message": "Failed to apply watermark"})
             
    return JSONResponse({"results": results})

if __name__ == '__main__':
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=True)
