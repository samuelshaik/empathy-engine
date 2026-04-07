"""
Empathy Engine — FastAPI backend v2
"""
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from utils.emotion import analyze_emotion
from utils.tts import generate_audio

app = FastAPI(title="Empathy Engine", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static/audio", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


class SynthRequest(BaseModel):
    text: str
    use_api: bool = False


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/synthesize")
async def synthesize(body: SynthRequest):
    text = body.text.strip()
    if not text:
        return JSONResponse({"error": "Text cannot be empty."}, status_code=400)
    if len(text) > 1000:
        return JSONResponse({"error": "Text too long (max 1000 chars)."}, status_code=400)

    try:
        emotion_result = analyze_emotion(text)

        tts_result = generate_audio(
            text=text,
            emotion=emotion_result["label"],
            intensity=emotion_result["intensity"],
            voice_params=emotion_result.get("voice_params"),
            use_api=bool(body.use_api),   # ← explicit cast, no ambiguity
        )

        vp = tts_result.get("voice_params") or {}
        if not isinstance(vp, dict):
            vp = {}

        return JSONResponse({
            "emotion": {
                "label":      emotion_result.get("label", "neutral"),
                "intensity":  round(float(emotion_result.get("intensity", 0.5)), 4),
                "confidence": round(float(emotion_result.get("confidence", 0.5)), 4),
                "all_scores": emotion_result.get("all_scores", {}),
                "source":     emotion_result.get("source", "textblob"),
            },
            "tts": {
                "method":  tts_result.get("method", "unknown"),
                "emotion": tts_result.get("emotion", "neutral"),
                "voice_params": {
                    "rate":   round(float(vp.get("rate",   1.0)), 3),
                    "pitch":  round(float(vp.get("pitch",  0)),   2),
                    "volume": round(float(vp.get("volume", 0.9)), 3),
                },
            },
            "audio_url": "/" + tts_result["file_path"].replace("\\", "/"),
        })

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.get("/static/audio/{filename}")
async def serve_audio(filename: str):
    path = f"static/audio/{filename}"
    if os.path.exists(path):
        return FileResponse(path, media_type="audio/mpeg")
    return JSONResponse({"error": "File not found"}, status_code=404)