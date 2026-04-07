# 🎙 Empathy Engine

**Emotion-Aware Speech Synthesis** — detects the emotional tone of text and synthesizes expressive, human-like audio that matches the mood.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **Hybrid Emotion Detection** | TextBlob polarity → Groq LLM upgrade when confidence is low |
| **Granular Emotions** | 10 emotions: joy, excitement, love, surprise, neutral, curious, sadness, fear, anger, disgust |
| **Intensity Scaling** | Vocal parameters scale smoothly with emotion intensity |
| **3-Layer TTS Cascade** | ElevenLabs (best) → gTTS (good) → pyttsx3 (always offline) |
| **Beautiful Web UI** | Dark glassmorphism, animated waveform, emotion spectrum |
| **No API keys required** | Works fully offline with pyttsx3 |

---

## 🗂 Project Structure

```
empathy-engine/
├── main.py              # FastAPI app (routes + startup)
├── utils/
│   ├── emotion.py       # Hybrid emotion analyser (TextBlob + Groq)
│   └── tts.py           # Hybrid TTS (ElevenLabs → gTTS → pyttsx3)
├── templates/
│   └── index.html       # Jinja2 UI (single-page)
├── static/
│   └── audio/           # Generated .mp3 files (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Setup & Run

### 1. Clone & create virtual environment

```bash
git clone <your-repo-url>
cd empathy-engine
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python -m textblob.download_corpora   # downloads TextBlob data
```

On macOS/Linux, install ffmpeg for pydub audio post-processing (used with gTTS):

```bash
brew install ffmpeg      # macOS
sudo apt install ffmpeg  # Ubuntu/Debian
```

### 3. Configure environment (optional but recommended)

```bash
cp .env.example .env
# Edit .env and add your API keys
```

| Key | Source | Effect |
|---|---|---|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) (free) | Better emotion detection for ambiguous text |
| `ELEVENLABS_API_KEY` | [elevenlabs.io](https://elevenlabs.io) (free tier) | Expressive, human-like voices |

> **No keys? No problem.** The app works fully offline using TextBlob + pyttsx3.

### 4. Run

```bash
uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## 🧠 Design: Emotion → Voice Mapping

### Detection Pipeline

```
Input Text
    │
    ▼
TextBlob (polarity, subjectivity)
    │
    ├─ confidence ≥ 0.4 → use TextBlob result
    │
    └─ confidence < 0.4 → Groq LLM (llama3-8b) → richer classification
                               │
                               ▼
                         label + intensity + confidence
```

### Voice Parameter Mapping

Each emotion has a base set of vocal parameters. Intensity (0–1) scales the deviation from neutral:

| Emotion | Rate | Pitch | Volume | Character |
|---|---|---|---|---|
| `joy` | +12% | +2st | 100% | Light, bright |
| `excitement` | +25% | +4st | 100% | Fast, high-energy |
| `love` | −5% | +1st | 92% | Slow, warm |
| `surprise` | +15% | +5st | 100% | Sharp rise |
| `neutral` | base | 0 | 90% | Flat, clear |
| `curious` | +5% | +2st | 88% | Gentle uptick |
| `sadness` | −18% | −3st | 75% | Slow, quiet |
| `fear` | +10% | −1st | 80% | Tense |
| `anger` | +20% | −2st | 100% | Hard, fast |
| `disgust` | −10% | −2st | 82% | Low, flat |

**Intensity scaling example**: text classified as `excitement` with intensity 0.5 gets *half* the rate/pitch change vs intensity 1.0 — so "This is good" sounds mildly upbeat while "THIS IS THE BEST NEWS EVER!!" sounds genuinely energetic.

### TTS Cascade

```
use_api = True?
    ├── ElevenLabs API (emotion-matched voice + settings)
    │       └── fail → gTTS + pydub post-processing (rate/volume)
    └── (skip)
    
Always available fallback:
    └── pyttsx3 offline (rate + volume from voice_params)
```

---

## 📡 API Reference

### `POST /api/synthesize`

```json
{
  "text": "I can't believe this is happening!",
  "use_api": true
}
```

**Response:**

```json
{
  "emotion": {
    "label": "excitement",
    "intensity": 0.84,
    "confidence": 0.76,
    "all_scores": { "joy": 0.4, "excitement": 0.3, ... },
    "voice_params": { "rate": 1.21, "pitch": 3.36, "volume": 1.0 },
    "source": "textblob"
  },
  "tts": {
    "file_path": "static/audio/abc123.mp3",
    "method": "elevenlabs",
    "voice_params": { ... },
    "emotion": "excitement"
  },
  "audio_url": "/static/audio/abc123.mp3"
}
```