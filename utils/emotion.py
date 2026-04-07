

import os
import re
import json
import requests
from textblob import TextBlob
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


# ── EMOTION MAPS ──
VALID_LABELS = {
    "joy", "excitement", "love", "surprise", "neutral",
    "curious", "sadness", "fear", "anger", "disgust",
}

VOICE_PARAMS_MAP = {
    "joy":        {"rate": 1.12, "pitch":  2,  "volume": 1.0},
    "excitement": {"rate": 1.25, "pitch":  4,  "volume": 1.0},
    "love":       {"rate": 0.95, "pitch":  1,  "volume": 0.92},
    "surprise":   {"rate": 1.15, "pitch":  5,  "volume": 1.0},
    "neutral":    {"rate": 1.00, "pitch":  0,  "volume": 0.90},
    "curious":    {"rate": 1.05, "pitch":  2,  "volume": 0.88},
    "sadness":    {"rate": 0.82, "pitch": -3,  "volume": 0.75},
    "fear":       {"rate": 1.10, "pitch": -1,  "volume": 0.80},
    "anger":      {"rate": 1.20, "pitch": -2,  "volume": 1.0},
    "disgust":    {"rate": 0.90, "pitch": -2,  "volume": 0.82},
}

POLARITY_MAP = [
    ( 0.55,  1.01, "excitement"),
    ( 0.25,  0.55, "joy"),
    ( 0.08,  0.25, "curious"),
    (-0.08,  0.08, "neutral"),
    (-0.28, -0.08, "sadness"),
    (-0.55, -0.28, "anger"),
    (-1.01, -0.55, "disgust"),
]

# ── KEYWORD OVERRIDE RULES ──
# (regex_pattern, label, base_intensity)  — first match wins per label
KEYWORD_RULES = [
    # Anger / frustration
    (r"\b(furious|outraged|enraged|livid|infuriated|seething)\b",             "anger",      0.92),
    (r"\b(angry|angered|mad|rage|hatred|hate)\b",                             "anger",      0.80),
    (r"\b(frustrated|frustrating|frustration|fed up|so annoying|annoying)\b", "anger",      0.72),
    (r"\b(wasted|useless|nothing.{0,6}works?|not working|broken|stupid)\b",   "anger",      0.60),
    (r"\b(irritated|irritating|irritation|pissed|upset)\b",                   "anger",      0.65),

    # Sadness / grief
    (r"\b(devastated|heartbroken|grief|grieving|bereaved|mourning)\b",        "sadness",    0.93),
    (r"\b(depressed|depression|hopeless|despair|miserable|worthless)\b",      "sadness",    0.85),
    (r"\b(sad|saddened|deeply sad|sorrowful|tearful|crying|sobbing)\b",       "sadness",    0.75),
    (r"\b(lonely|alone|isolated|abandoned|lost|empty)\b",                     "sadness",    0.65),
    (r"\b(disappointed|disappointing|disappointment)\b",                      "sadness",    0.60),
    (r"\b(falling apart|everything.{0,6}falling|nothing.{0,6}left)\b",        "sadness",    0.70),

    # Fear / anxiety
    (r"\b(terrified|terror|horrified|horror|panic|panicking)\b",              "fear",       0.90),
    (r"\b(scared|afraid|frightened|fearful|dread|dreading)\b",                "fear",       0.78),
    (r"\b(anxious|anxiety|nervous|worried|worrying|paranoid)\b",              "fear",       0.68),

    # Excitement / joy
    (r"\b(ecstatic|thrilled|elated|overjoyed|euphoric)\b",                    "excitement", 0.95),
    (r"\b(excited|so excited|can.?t wait|pumped|hyped|amazing|incredible)\b", "excitement", 0.82),
    (r"\b(best day|best.{0,6}ever|fantastic|wonderful|brilliant|splendid)\b", "joy",        0.80),
    (r"\b(happy|happiness|delighted|glad|pleased|joyful|cheerful)\b",         "joy",        0.70),
    (r"\b(great|awesome|superb|terrific|love it|love this)\b",                "joy",        0.60),

    # Love
    (r"\b(love you|i love|adore|cherish|devoted|my heart|darling|sweetheart)\b","love",     0.88),
    (r"\b(affection|affectionate|tender|warm feeling|romantic)\b",            "love",       0.72),

    # Surprise
    (r"\b(oh wow|oh my god|omg|unbelievable|can.?t believe|no way)\b",        "surprise",   0.85),
    (r"\b(shocked|shocking|astonished|astonishing|astounded|stunned)\b",      "surprise",   0.80),
    (r"\b(unexpected|didn.?t expect|wasn.?t expecting|caught me off guard)\b", "surprise",   0.72),

    # Curiosity
    (r"\b(i wonder|wondering|curious|how does|why does|what if)\b",           "curious",    0.70),
    (r"\b(fascinating|intriguing|interesting|tell me more)\b",                "curious",    0.65),

    # Disgust
    (r"\b(disgusting|disgusted|revolting|repulsive|repulsed|gross|nauseating)\b","disgust",  0.88),
    (r"\b(awful|horrible|terrible|dreadful|appalling|abhorrent)\b",           "disgust",    0.70),
]

_KEYWORD_RE = [
    (re.compile(pat, re.IGNORECASE), lbl, inten)
    for pat, lbl, inten in KEYWORD_RULES
]


# ── HELPERS ───
def _polarity_to_label(polarity: float) -> str:
    for lo, hi, label in POLARITY_MAP:
        if lo <= polarity < hi:
            return label
    return "neutral"


def _keyword_detect(text: str) -> dict | None:
    """Scan keyword patterns; returns partial result dict or None."""
    hits: dict[str, list[float]] = {}
    for cre, lbl, inten in _KEYWORD_RE:
        if cre.search(text):
            hits.setdefault(lbl, []).append(inten)

    if not hits:
        return None

    dominant   = max(hits, key=lambda k: (len(hits[k]), sum(hits[k])))
    intensities = hits[dominant]
    intensity  = round(min(sum(intensities) / len(intensities) + 0.08 * (len(intensities) - 1), 1.0), 3)
    confidence = round(min(0.60 + 0.10 * len(intensities), 0.95), 3)

    return {"label": dominant, "intensity": intensity, "confidence": confidence, "source": "keyword"}


def _textblob_scores(text: str) -> dict:
    blob         = TextBlob(text)
    polarity     = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    label        = _polarity_to_label(polarity)

    if label == "joy" and subjectivity > 0.75:
        label = "love"

    pos = max(0.0, polarity)
    neg = max(0.0, -polarity)
    all_scores = {
        "joy":        round(pos * 0.5, 3),
        "excitement": round(pos * 0.3, 3),
        "love":       round(pos * subjectivity * 0.2, 3),
        "surprise":   round(subjectivity * 0.1, 3),
        "neutral":    round(max(0.0, 1 - subjectivity - abs(polarity) * 0.5), 3),
        "curious":    round(subjectivity * 0.15, 3),
        "sadness":    round(neg * 0.5, 3),
        "fear":       round(neg * 0.15, 3),
        "anger":      round(neg * 0.3, 3),
        "disgust":    round(neg * 0.1, 3),
    }
    raw_conf = min(abs(polarity) * 1.3 + subjectivity * 0.4, 1.0)
    return {
        "label":        label,
        "polarity":     round(polarity, 4),
        "subjectivity": round(subjectivity, 4),
        "all_scores":   all_scores,
        "confidence":   round(raw_conf, 3),
        "intensity":    round(min(abs(polarity) * 1.5 + subjectivity * 0.25, 1.0), 3),
        "source":       "textblob",
    }


def _groq_emotion(text: str) -> dict | None:
    if not GROQ_API_KEY:
        return None
    try:
        prompt = (
            "You are an expert emotion classifier. Analyse the text and respond "
            "with ONLY a JSON object — no preamble, no markdown:\n"
            "{\n"
            '  "label": "one of: joy|excitement|love|surprise|neutral|curious|sadness|fear|anger|disgust",\n'
            '  "intensity": <float 0-1>,\n'
            '  "confidence": <float 0-1>,\n'
            '  "reasoning": "<one short sentence>"\n'
            "}\n\n"
            f'Text: "{text}"'
        )
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": "llama3-8b-8192",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.15,
                "max_tokens": 200,
            },
            timeout=8,
        )
        raw   = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group())
        label  = parsed.get("label", "neutral")
        if label not in VALID_LABELS:
            label = "neutral"
        return {
            "label":      label,
            "intensity":  float(parsed.get("intensity", 0.5)),
            "confidence": float(parsed.get("confidence", 0.7)),
            "source":     "groq-llm",
            "reasoning":  parsed.get("reasoning", ""),
        }
    except Exception:
        return None


def _build_all_scores(label: str, intensity: float, tb_scores: dict) -> dict:
    """Combine keyword/groq winner with textblob secondary scores."""
    scores = {k: 0.0 for k in VALID_LABELS}
    scores[label] = round(intensity, 3)
    related = {
        "anger":      [("disgust", 0.3), ("fear", 0.15)],
        "sadness":    [("fear", 0.2),    ("neutral", 0.15)],
        "joy":        [("excitement", 0.4), ("love", 0.2)],
        "excitement": [("joy", 0.35),    ("surprise", 0.2)],
        "love":       [("joy", 0.3),     ("excitement", 0.1)],
        "fear":       [("sadness", 0.25),("anger", 0.1)],
        "surprise":   [("excitement", 0.2), ("curious", 0.2)],
        "curious":    [("surprise", 0.15), ("neutral", 0.2)],
        "disgust":    [("anger", 0.3),   ("sadness", 0.1)],
        "neutral":    [("curious", 0.1)],
    }
    for rel_lbl, weight in related.get(label, []):
        scores[rel_lbl] = round(intensity * weight, 3)
    # blend in textblob for non-dominant emotions
    for k, v in tb_scores.items():
        if k != label:
            scores[k] = round(max(scores.get(k, 0.0), v * 0.5), 3)
    return scores


# ── PUBLIC API ────
def analyze_emotion(text: str) -> dict:
    """
    Three-layer hybrid detection:
      1. Keyword pattern rules    — fast, handles obvious emotion words TextBlob misses
      2. TextBlob polarity        — baseline sentiment
      3. Groq LLM fallback        — nuanced edge cases
    """
    tb = _textblob_scores(text)

    # Layer 1 — keyword override
    kw = _keyword_detect(text)
    if kw and kw["confidence"] >= 0.55:
        all_scores = _build_all_scores(kw["label"], kw["intensity"], tb["all_scores"])
        final = {**tb, **kw, "all_scores": all_scores}
    else:
        final = tb
        # Layer 3 — Groq fallback for low-confidence cases
        if final["confidence"] < 0.38:
            groq = _groq_emotion(text)
            if groq and groq["confidence"] > final["confidence"]:
                all_scores = _build_all_scores(groq["label"], groq["intensity"], tb["all_scores"])
                final = {**tb, **groq, "all_scores": all_scores}

    # Build interpolated voice params
    label      = final["label"]
    intensity  = final["intensity"]
    base_vp    = VOICE_PARAMS_MAP.get(label, VOICE_PARAMS_MAP["neutral"])
    neutral_vp = VOICE_PARAMS_MAP["neutral"]

    final["voice_params"] = {
        "rate":   round(neutral_vp["rate"]   + (base_vp["rate"]   - neutral_vp["rate"])   * intensity, 3),
        "pitch":  round(neutral_vp["pitch"]  + (base_vp["pitch"]  - neutral_vp["pitch"])  * intensity, 2),
        "volume": round(neutral_vp["volume"] + (base_vp["volume"] - neutral_vp["volume"]) * intensity, 3),
    }
    return final