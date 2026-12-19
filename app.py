"""
Project: TSR OCR V2
Model Developer: Nithin V S
Intern ID: A2957
Role: AI/ML Intern
Organization: VDart Academy

Fine-tuned Tamil and English OCR model based on PP-OCRv5.
"""

import os
import secrets
import time
from contextlib import asynccontextmanager
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from starlette.concurrency import run_in_threadpool
from ocr_engine import OCREngine

@asynccontextmanager
async def lifespan(app):
    app.state.engine = OCREngine()
    yield

app = FastAPI(
    title="TSR OCR V2",
    version="2.0.0",
    description=(
        "Fine-tuned Tamil and English OCR API.\n\n"
        "**Developed by:** Nithin V S\n\n"
        "**Role:** AI/ML Intern\n\n"
        "**Organization:** VDart Academy"
    ),
    lifespan=lifespan
)

@app.get('/health')
def health():
    return {
        'status': 'ok',
        'model': 'TSR OCR V2'
    }

@app.post('/ocr')
async def ocr(file: UploadFile = File(...), x_api_key: str = Header(default='')):
    key = os.environ.get('OCR_API_KEY')
    if not key or not secrets.compare_digest(key, x_api_key):
        raise HTTPException(401, 'Invalid API key')
    try:
        raw = await file.read(20 * 1024 * 1024 + 1)
    finally:
        await file.close()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, 'Image exceeds 20 MB')
    try:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(400, 'Invalid image')
    if image.shape[0] * image.shape[1] > 25_000_000:
        raise HTTPException(413, 'Image exceeds pixel limit')
    start = time.perf_counter()
    result = await run_in_threadpool(app.state.engine.recognize_page, image)
    result['elapsed_seconds'] = round(time.perf_counter() - start, 3)
    result['model'] = 'Nithorix OCR V2'
    return result
