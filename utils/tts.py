"""
utils/tts.py  — v4  (drop-in replacement)

ROOT CAUSE FIX:
  The old code called generate_audio(use_api=bool(body.use_api)) correctly,
  but inside _tts_elevenlabs() the requests.post() call used model_id
  "eleven_monolingual_v1" which is DEPRECATED on new ElevenLabs accounts.
  New accounts only support "eleven_turbo_v2" or "eleven_multilingual_v2".
  The API returned HTTP 422 (not 401), which the old code didn't log clearly,
  so it silently fell back to macos-say every time.

  Additionally, load_dotenv() was called at module level but AFTER the
  constant assignment  ELEVENLABS_API_KEY = os.getenv(...)  which meant the
  .env file was read AFTER the variable was already set to "".

FIXES:
  1. load_dotenv() called first, key read lazily inside the function.
  2. Model updated to eleven_turbo_v2_5 (fastest, works on all account tiers).
  3. Full HTTP error body printed on failure so you always know why.
  4. macOS-say prosody tuned for naturalness — lower base WPM, subtle pitch.
  5. Natural pause injection between sentences.
  6. Fallback chain is explicit and logged at every step.
"""

import os
import re
import uuid
import math
import logging
import platform
import subprocess

import requests
from dotenv import load_dotenv

# ── Load .env FIRST, then read keys ─────
load_dotenv(override=True)

logger = logging.getLogger("empathy.tts")
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s: %(message)s",
)

AUDIO_DIR = "static/audio"


def _get_eleven_key() -> str:
    """Read key fresh every call so hot-reloading .env works."""
    return (os.getenv("ELEVENLABS_API_KEY") or "").strip()


# ── ElevenLabs voice IDs ──
ELEVENLABS_VOICES = {
    "joy":        "21m00Tcm4TlvDq8ikWAM",   # Rachel
    "excitement": "ErXwobaYiN019PkySvjV",   # Antoni
    "love":       "21m00Tcm4TlvDq8ikWAM",   # Rachel (warm)
    "surprise":   "VR6AewLTigWG4xSOukaG",   # Arnold
    "neutral":    "21m00Tcm4TlvDq8ikWAM",   # Rachel
    "curious":    "AZnzlk1XvdvUeBnXmlld",   # Adam
    "sadness":    "pNInz6obpgDQGcFmaJgB",   # Nicole
    "fear":       "yoZ06aMxZJJ28mfd3POQ",   # Sam
    "anger":      "TxGEqnHWrfWFTfGW9XjX",   # Josh
    "disgust":    "pNInz6obpgDQGcFmaJgB",   # Nicole
}

ELEVENLABS_SETTINGS = {
    "joy":        {"stability": 0.40, "similarity_boost": 0.82, "style": 0.55, "use_speaker_boost": True},
    "excitement": {"stability": 0.22, "similarity_boost": 0.88, "style": 0.75, "use_speaker_boost": True},
    "love":       {"stability": 0.62, "similarity_boost": 0.80, "style": 0.40, "use_speaker_boost": True},
    "surprise":   {"stability": 0.28, "similarity_boost": 0.82, "style": 0.65, "use_speaker_boost": True},
    "neutral":    {"stability": 0.78, "similarity_boost": 0.78, "style": 0.05, "use_speaker_boost": True},
    "curious":    {"stability": 0.52, "similarity_boost": 0.80, "style": 0.30, "use_speaker_boost": True},
    "sadness":    {"stability": 0.82, "similarity_boost": 0.72, "style": 0.18, "use_speaker_boost": True},
    "fear":       {"stability": 0.42, "similarity_boost": 0.76, "style": 0.48, "use_speaker_boost": True},
    "anger":      {"stability": 0.28, "similarity_boost": 0.88, "style": 0.70, "use_speaker_boost": True},
    "disgust":    {"stability": 0.55, "similarity_boost": 0.74, "style": 0.28, "use_speaker_boost": True},
}

# ── macOS voices ─────
MACOS_VOICES = {
    "joy":        "Samantha",
    "excitement": "Samantha",
    "love":       "Samantha",
    "surprise":   "Samantha",
    "neutral":    "Samantha",
    "curious":    "Karen",
    "sadness":    "Moira",
    "fear":       "Samantha",
    "anger":      "Daniel",
    "disgust":    "Daniel",
}

# Natural speaking rate: 155 WPM base (was 175 — too fast, sounds robotic)
# Pitch deviations kept subtle: max ±3 semitones
MACOS_PROSODY = {
    "joy":        {"rate": 172, "pbas":  1.5, "volm": 1.00},
    "excitement": {"rate": 190, "pbas":  2.5, "volm": 1.00},
    "love":       {"rate": 152, "pbas":  1.0, "volm": 0.96},
    "surprise":   {"rate": 180, "pbas":  3.0, "volm": 0.98},
    "neutral":    {"rate": 158, "pbas":  0.0, "volm": 0.94},
    "curious":    {"rate": 163, "pbas":  1.5, "volm": 0.92},
    "sadness":    {"rate": 132, "pbas": -2.5, "volm": 0.80},
    "fear":       {"rate": 172, "pbas": -0.5, "volm": 0.84},
    "anger":      {"rate": 185, "pbas": -1.5, "volm": 1.00},
    "disgust":    {"rate": 145, "pbas": -1.5, "volm": 0.86},
}
_NEUTRAL_P = MACOS_PROSODY["neutral"]


# ── helpers ──────

def _new_path(ext: str = "mp3") -> str:
    os.makedirs(AUDIO_DIR, exist_ok=True)
    return os.path.join(AUDIO_DIR, f"{uuid.uuid4().hex}.{ext}")


def _is_macos() -> bool:
    return platform.system() == "Darwin"


def _add_pauses(text: str) -> str:
    """Insert [[slnc N]] markers so macOS say sounds less rushed."""
    text = re.sub(r'([.!?])\s+', r'\1 [[slnc 250]] ', text)
    text = re.sub(r'([,;:])\s+', r'\1 [[slnc 110]] ', text)
    text = re.sub(r'\s[–—]\s', ' [[slnc 160]] ', text)
    return text


# ── Layer 1: ElevenLabs ─────

def _tts_elevenlabs(text: str, emotion: str, intensity: float) -> str | None:
    api_key = _get_eleven_key()

    if not api_key:
        logger.warning("ElevenLabs: ELEVENLABS_API_KEY not set in .env — skipping")
        return None

    logger.info(f"ElevenLabs: attempting synthesis (key: ...{api_key[-6:]})")

    voice_id = ELEVENLABS_VOICES.get(emotion, ELEVENLABS_VOICES["neutral"])
    settings = dict(ELEVENLABS_SETTINGS.get(emotion, ELEVENLABS_SETTINGS["neutral"]))
    settings["style"] = round(min(settings["style"] * (0.5 + intensity * 0.5), 1.0), 3)

    # Try three models in order — stops at first success
    for model_id in ("eleven_turbo_v2_5", "eleven_turbo_v2", "eleven_monolingual_v1"):
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        try:
            resp = requests.post(
                url,
                headers={
                    "xi-api-key":   api_key,
                    "Content-Type": "application/json",
                    "Accept":       "audio/mpeg",
                },
                json={
                    "text":          text,
                    "model_id":      model_id,
                    "voice_settings": settings,
                },
                timeout=25,
            )

            if resp.status_code == 200:
                ct = resp.headers.get("content-type", "")
                if "audio" not in ct and "mpeg" not in ct:
                    logger.error(f"ElevenLabs [{model_id}]: 200 but content-type='{ct}', body={resp.text[:200]}")
                    continue

                path = _new_path("mp3")
                with open(path, "wb") as f:
                    f.write(resp.content)

                if os.path.getsize(path) < 1024:
                    logger.error(f"ElevenLabs [{model_id}]: response < 1KB, probably an error: {resp.text[:200]}")
                    os.remove(path)
                    continue

                sz = os.path.getsize(path)
                logger.info(f"ElevenLabs [{model_id}]: ✅ success — {sz} bytes, voice={voice_id}")
                return path

            elif resp.status_code == 401:
                logger.error(f"ElevenLabs: 401 Unauthorized — your API key is invalid or expired")
                logger.error(f"  Key used: ...{api_key[-8:]}")
                return None   # No point trying other models

            elif resp.status_code == 422:
                logger.warning(f"ElevenLabs [{model_id}]: 422 Unprocessable — model not supported on this account, trying next")
                logger.warning(f"  Response: {resp.text[:300]}")
                continue   # Try next model

            elif resp.status_code == 429:
                logger.warning("ElevenLabs: 429 Rate limited / quota exceeded")
                return None

            else:
                logger.error(f"ElevenLabs [{model_id}]: HTTP {resp.status_code} — {resp.text[:300]}")
                continue

        except requests.Timeout:
            logger.warning(f"ElevenLabs [{model_id}]: timeout after 25s")
            continue
        except Exception as e:
            logger.error(f"ElevenLabs [{model_id}]: exception — {e}")
            continue

    logger.error("ElevenLabs: all models failed")
    return None


# ── Layer 2: gTTS ──────

def _tts_gtts(text: str, voice_params: dict) -> str | None:
    try:
        from gtts import gTTS
        rate   = voice_params.get("rate",   1.0)
        volume = voice_params.get("volume", 0.9)
        slow   = rate < 0.88

        tts      = gTTS(text=text, lang="en", slow=slow)
        raw_path = _new_path("mp3")
        tts.save(raw_path)

        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_mp3(raw_path)

            # Rate correction via frame-rate (no pitch distortion)
            if abs(rate - 1.0) > 0.04:
                audio = audio._spawn(
                    audio.raw_data,
                    overrides={"frame_rate": int(audio.frame_rate * rate)}
                ).set_frame_rate(44100)

            # Volume
            if abs(volume - 0.9) > 0.05:
                db = 20 * math.log10(max(volume / 0.9, 0.01))
                audio = audio + db

            out_path = _new_path("mp3")
            audio.export(out_path, format="mp3", bitrate="128k")
            try:
                os.remove(raw_path)
            except Exception:
                pass
            logger.info("gTTS: ✅ synthesized with pydub rate correction")
            return out_path

        except ImportError:
            logger.info("gTTS: pydub not available — using raw output")
            return raw_path

    except Exception as e:
        logger.error(f"gTTS: {e}")
        return None


# ── Layer 3: macOS say ─────

def _tts_macos_say(text: str, emotion: str, intensity: float) -> str | None:
    if not _is_macos():
        return None

    try:
        n    = _NEUTRAL_P
        t    = MACOS_PROSODY.get(emotion, n)
        rate = int(  n["rate"] + (t["rate"] - n["rate"]) * intensity)
        pbas = round(n["pbas"] + (t["pbas"] - n["pbas"]) * intensity, 1)
        volm = round(n["volm"] + (t["volm"] - n["volm"]) * intensity, 3)

        voice      = MACOS_VOICES.get(emotion, "Samantha")
        clean_text = _add_pauses(text)
        speech     = f"[[rate {rate}]][[pbas {pbas}]][[volm {volm}]] {clean_text}"
        aiff_path  = _new_path("aiff")

        # Try chosen voice → Samantha → no voice flag
        for cmd in (
            ["say", "-v", voice,      "-o", aiff_path, speech],
            ["say", "-v", "Samantha", "-o", aiff_path, speech],
            ["say",                   "-o", aiff_path, speech],
        ):
            r = subprocess.run(cmd, capture_output=True, timeout=30)
            if r.returncode == 0 and os.path.exists(aiff_path):
                break
        else:
            logger.error("macOS-say: all voice attempts failed")
            return None

        # Convert AIFF → MP3 via ffmpeg
        mp3_path = _new_path("mp3")
        ff = subprocess.run(
            ["ffmpeg", "-y", "-i", aiff_path,
             "-codec:a", "libmp3lame", "-q:a", "3", "-ar", "44100", mp3_path],
            capture_output=True, timeout=20,
        )
        try:
            os.remove(aiff_path)
        except Exception:
            pass

        if ff.returncode == 0 and os.path.exists(mp3_path):
            logger.info(f"macOS-say: ✅ synthesized (rate={rate} wpm, pbas={pbas}st, voice={voice})")
            return mp3_path

        # ffmpeg missing — pydub fallback
        try:
            from pydub import AudioSegment
            aiff2 = _new_path("aiff")
            subprocess.run(["say", "-v", voice, "-o", aiff2, speech], capture_output=True, timeout=30)
            if os.path.exists(aiff2):
                AudioSegment.from_file(aiff2, format="aiff").export(mp3_path, format="mp3", bitrate="128k")
                os.remove(aiff2)
                logger.info("macOS-say: ✅ synthesized via pydub")
                return mp3_path
        except Exception as e:
            logger.warning(f"macOS-say pydub fallback: {e}")

        logger.error("macOS-say: conversion failed — run: brew install ffmpeg")
        return None

    except Exception as e:
        logger.error(f"macOS-say: {e}")
        return None


# ── Layer 4: pyttsx3 ────

def _tts_pyttsx3(text: str, voice_params: dict) -> str | None:
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate",   int(155 * voice_params.get("rate", 1.0)))
        engine.setProperty("volume", voice_params.get("volume", 0.9))
        path = _new_path("mp3")
        engine.save_to_file(text, path)
        engine.runAndWait()
        engine.stop()
        if os.path.exists(path) and os.path.getsize(path) > 512:
            logger.info("pyttsx3: ✅ synthesized")
            return path
        return None
    except Exception as e:
        logger.error(f"pyttsx3: {e}")
        return None


# ── PUBLIC API ────

def generate_audio(
    text: str,
    emotion: str,
    intensity: float,
    voice_params: dict = None,
    use_api: bool = False,
) -> dict:
    """
    use_api=True  → ElevenLabs → gTTS → macOS-say → pyttsx3
    use_api=False → macOS-say → pyttsx3
    """
    from utils.emotion import VOICE_PARAMS_MAP
    if voice_params is None:
        voice_params = VOICE_PARAMS_MAP.get(emotion, VOICE_PARAMS_MAP["neutral"])

    path   = None
    method = "unknown"

    if use_api:
        logger.info("=== TTS: use_api=True, trying ElevenLabs first ===")
        path = _tts_elevenlabs(text, emotion, intensity)
        if path:
            method = "elevenlabs"
        else:
            logger.info("ElevenLabs failed — trying gTTS")
            path = _tts_gtts(text, voice_params)
            if path:
                method = "gtts"
    else:
        logger.info("=== TTS: use_api=False, using offline engines ===")

    if not path:
        path = _tts_macos_say(text, emotion, intensity)
        if path:
            method = "macos-say"

    if not path:
        path = _tts_pyttsx3(text, voice_params)
        if path:
            method = "pyttsx3-offline"

    if not path:
        raise RuntimeError(
            "All TTS engines failed. "
            "Ensure ffmpeg is installed: brew install ffmpeg"
        )

    return {
        "file_path":    path,
        "method":       method,
        "voice_params": voice_params,
        "emotion":      emotion,
    }