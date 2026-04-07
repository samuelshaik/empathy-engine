#!/usr/bin/env python3
"""
diagnose.py — run this ONCE to see exactly why ElevenLabs isn't working.

Usage:
  source venv/bin/activate
  python diagnose.py
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv(override=True)

print("\n" + "="*60)
print("  EMPATHY ENGINE — DIAGNOSTICS")
print("="*60)

# ── 1. Check .env keys ────────────────────────────────────────────
eleven_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
groq_key   = os.getenv("GROQ_API_KEY", "").strip()

print(f"\n[1] ELEVENLABS_API_KEY : ", end="")
if not eleven_key:
    print("❌  NOT SET  (missing from .env)")
elif eleven_key.startswith("sk_"):
    print(f"✓  present  (…{eleven_key[-8:]})")
else:
    print(f"⚠  present but unusual format: {eleven_key[:12]}…")

print(f"    GROQ_API_KEY        : ", end="")
if not groq_key:
    print("⚠  not set (emotion detection falls back to TextBlob)")
else:
    print(f"✓  present  (…{groq_key[-8:]})")

# ── 2. Test ElevenLabs API ────────────────────────────────────────
if eleven_key:
    print("\n[2] Testing ElevenLabs API…")
    try:
        import requests

        # First check: user info / subscription
        info_resp = requests.get(
            "https://api.elevenlabs.io/v1/user",
            headers={"xi-api-key": eleven_key},
            timeout=10,
        )
        print(f"    /v1/user → HTTP {info_resp.status_code}")
        if info_resp.status_code == 200:
            u = info_resp.json()
            sub = u.get("subscription", {})
            print(f"    ✓  Authenticated!")
            print(f"    Tier      : {sub.get('tier', 'unknown')}")
            print(f"    Chars used: {sub.get('character_count', '?')} / {sub.get('character_limit', '?')}")
        elif info_resp.status_code == 401:
            print("    ❌  401 Unauthorized — key is INVALID or EXPIRED")
            print("       Go to https://elevenlabs.io → Profile → API Keys")
            sys.exit(1)
        else:
            print(f"    ⚠  Unexpected status: {info_resp.text[:200]}")

        # Second check: try actual synthesis
        print("\n[3] Testing text-to-speech synthesis…")
        VOICE_ID = "21m00Tcm4TlvDq8ikWAM"   # Rachel — available on all tiers

        for model in ("eleven_turbo_v2_5", "eleven_turbo_v2", "eleven_monolingual_v1"):
            resp = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}",
                headers={
                    "xi-api-key":   eleven_key,
                    "Content-Type": "application/json",
                    "Accept":       "audio/mpeg",
                },
                json={
                    "text":     "Hello! This is a test.",
                    "model_id": model,
                    "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
                },
                timeout=20,
            )
            ct = resp.headers.get("content-type", "")
            print(f"    model={model}  → HTTP {resp.status_code}  content-type={ct[:30]}")
            if resp.status_code == 200 and "audio" in ct:
                os.makedirs("static/audio", exist_ok=True)
                test_path = "static/audio/test_output.mp3"
                with open(test_path, "wb") as f:
                    f.write(resp.content)
                print(f"    ✅  SUCCESS! Audio saved → {test_path}  ({os.path.getsize(test_path)} bytes)")
                print(f"       ElevenLabs is WORKING with model: {model}")
                print(f"       Open in browser: http://127.0.0.1:8000/static/audio/test_output.mp3")
                break
            elif resp.status_code == 422:
                print(f"       ⚠  422 = model not on your plan, trying next…")
                print(f"       Detail: {resp.text[:200]}")
            elif resp.status_code == 401:
                print(f"       ❌  401 = key invalid")
                break
            elif resp.status_code == 429:
                print(f"       ❌  429 = quota exceeded (free tier uses ~10k chars/mo)")
                break
            else:
                print(f"       ✗  {resp.text[:200]}")
        else:
            print("    ❌  All models failed — see messages above")

    except ImportError:
        print("    ❌  'requests' not installed — run: pip install requests")
    except Exception as e:
        print(f"    ❌  Exception: {e}")

# ── 3. Check ffmpeg ───────────────────────────────────────────────
import subprocess
print("\n[4] Checking ffmpeg…")
r = subprocess.run(["ffmpeg", "-version"], capture_output=True)
if r.returncode == 0:
    ver = r.stdout.decode().split("\n")[0]
    print(f"    ✓  {ver}")
else:
    print("    ❌  ffmpeg NOT installed — macOS-say output will be AIFF only")
    print("       Fix: brew install ffmpeg")

# ── 4. Check macOS say voices ─────────────────────────────────────
import platform
if platform.system() == "Darwin":
    print("\n[5] Checking macOS voices…")
    r = subprocess.run(["say", "-v", "?"], capture_output=True)
    voices_raw = r.stdout.decode()
    for v in ["Samantha", "Karen", "Moira", "Daniel"]:
        found = v.lower() in voices_raw.lower()
        print(f"    {'✓' if found else '❌'}  {v}{'  ← not installed (Settings → Accessibility → Spoken Content)' if not found else ''}")

print("\n" + "="*60 + "\n")