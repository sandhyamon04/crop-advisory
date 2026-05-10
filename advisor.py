# -*- coding: utf-8 -*-
"""
advisor.py
==========
Core advisory engine.

Pipeline for each query:
  1. detect_lang()      — Unicode-range language detection
  2. classify_intent()  — Keyword-based intent classification
  3. extract_crop()     — Map crop keywords (EN/Tamil/Hindi/Telugu)
  4. extract_params()   — Parse soil/climate values from text
  5. get_*()            — Generate English advisory text
  6. translate_text()   — Translate to target language via deep-translator
  7. speak_text()       — gTTS text-to-speech (returns .mp3 path)
"""

import os
import re
import tempfile
import numpy as np
import joblib

from knowledge_base import DISEASE_DB, CROP_CARE, WEATHER_ADVICE

# ── gTTS ──────────────────────────────────────────────────────────────────────
try:
    from gtts import gTTS
    TTS_OK = True
except ImportError:
    TTS_OK = False

# ── deep-translator ───────────────────────────────────────────────────────────
try:
    from deep_translator import GoogleTranslator
    TRANSLATE_OK = True
except ImportError:
    TRANSLATE_OK = False

# ── Load ML models ─────────────────────────────────────────────────────────────
_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

def _load_models():
    model_path   = os.path.join(_MODEL_DIR, "crop_model.pkl")
    le_path      = os.path.join(_MODEL_DIR, "label_encoder.pkl")
    scaler_path  = os.path.join(_MODEL_DIR, "scaler.pkl")

    if not all(os.path.exists(p) for p in [model_path, le_path, scaler_path]):
        print("⚠️  Models not found. Run: python src/train_model.py")
        return None, None, None

    return (
        joblib.load(model_path),
        joblib.load(le_path),
        joblib.load(scaler_path),
    )

model, le, scaler = _load_models()

# ── Language map ───────────────────────────────────────────────────────────────
LANG_MAP = {
    "Auto-detect":         None,
    "English":             "en",
    "Tamil (தமிழ்)":       "ta",
    "Hindi (हिंदी)":        "hi",
    "Telugu (తెలుగు)":     "te",
    "Kannada (ಕನ್ನಡ)":     "kn",
    "Malayalam (മലയാളം)":  "ml",
}
LANG_NAMES = {
    "ta": "Tamil", "hi": "Hindi", "te": "Telugu",
    "kn": "Kannada", "ml": "Malayalam", "en": "English",
}
LANG_LIST = list(LANG_MAP.keys())


# ── 1. Language detection ──────────────────────────────────────────────────────
def detect_lang(text: str) -> str:
    """Detect language from Unicode block ranges."""
    if re.search(r"[\u0B80-\u0BFF]", text): return "ta"   # Tamil
    if re.search(r"[\u0900-\u097F]", text): return "hi"   # Devanagari (Hindi)
    if re.search(r"[\u0C00-\u0C7F]", text): return "te"   # Telugu
    if re.search(r"[\u0C80-\u0CFF]", text): return "kn"   # Kannada
    return "en"


# ── 2. Intent classification ───────────────────────────────────────────────────
def classify_intent(text: str) -> str:
    t = text.lower()
    if any(w in t for w in [
        "disease", "spot", "yellow", "wilt", "rot", "blight",
        "dying", "infected", "mold", "rust",
        "நோய்", "बीमारी", "రోగం",
    ]):
        return "disease"
    if any(w in t for w in [
        "which crop", "grow", "plant", "sow", "n=", "p=", "k=",
        "recommend", "soil", "என்ன பயிர்", "कौन फसल", "ఏ పంట",
    ]):
        return "crop"
    if any(w in t for w in [
        "rain", "drought", "heat", "cold", "wind", "weather",
        "மழை", "बारिश", "వర్షం",
    ]):
        return "weather"
    if any(w in t for w in [
        "pest", "insect", "worm", "aphid", "whitefly", "borer", "mite",
        "பூச்சி", "कीट", "పురుగు",
    ]):
        return "pest"
    if any(w in t for w in [
        "soil", "ph", "nitrogen", "phosphorus", "fertilizer",
        "மண்", "मिट्टी", "మట్టి",
    ]):
        return "soil"
    return "general"


# ── 3. Crop extraction ─────────────────────────────────────────────────────────
_CROP_MAP = {
    # English
    "rice": "rice", "wheat": "wheat", "maize": "maize", "corn": "maize",
    "tomato": "tomato", "potato": "potato", "cotton": "cotton",
    "banana": "banana", "sugarcane": "sugarcane", "groundnut": "groundnut",
    "mango": "mango", "coconut": "coconut", "chickpea": "chickpea",
    "coffee": "coffee", "grapes": "grapes", "papaya": "papaya",
    # Tamil
    "தக்காளி": "tomato", "நெல்": "rice", "வாழை": "banana",
    # Hindi
    "धान": "rice", "टमाटर": "tomato", "गेहूं": "wheat", "केला": "banana",
    # Telugu
    "వరి": "rice", "టమాటో": "tomato", "అరటి": "banana",
}

def extract_crop(text: str):
    for k, v in _CROP_MAP.items():
        if k in text.lower():
            return v
    return None


# ── 4. Soil/climate parameter extraction ──────────────────────────────────────
_PARAM_PATTERNS = [
    ("N",           ["n="]),
    ("P",           ["p="]),
    ("K",           ["k="]),
    ("temperature", ["temperature=", "temp="]),
    ("humidity",    ["humidity="]),
    ("ph",          ["ph="]),
    ("rainfall",    ["rainfall=", "rain="]),
]

def extract_params(text: str) -> dict:
    params = {}
    for param, patterns in _PARAM_PATTERNS:
        for pat in patterns:
            m = re.search(pat + r"([0-9.]+)", text.lower())
            if m:
                params[param] = float(m.group(1))
                break
    return params


# ── 5a. Disease advisory ───────────────────────────────────────────────────────
def get_disease_advice(text: str, crop) -> str:
    t = text.lower()
    crop = (crop or "").lower()
    if   "late blight"   in t or "potato" in crop: key = "potato_blight"
    elif "early blight"  in t or "tomato" in crop: key = "tomato_early"
    elif "brown spot"    in t or "rice"   in crop: key = "rice_brown"
    elif "rust"          in t or "wheat"  in crop: key = "wheat_rust"
    elif "corn"          in crop or "maize" in crop: key = "corn_blight"
    else: key = "tomato_early"

    d = DISEASE_DB[key]
    return (
        f"{d['severity']} DISEASE DETECTED: {d['name']}\n\n"
        f"CAUSE: {d['cause']}\n\n"
        f"TREATMENT: {d['treatment']}\n\n"
        f"PREVENTION: {d['prevention']}"
    )


# ── 5b. Crop recommendation ────────────────────────────────────────────────────
def get_crop_advice(params: dict, crop) -> str:
    if len(params) >= 3 and model is not None:
        feat   = np.array([[
            params.get("N", 90), params.get("P", 42), params.get("K", 43),
            params.get("temperature", 25), params.get("humidity", 70),
            params.get("ph", 6.5), params.get("rainfall", 150),
        ]])
        scaled = scaler.transform(feat)
        pred   = model.predict(scaled)[0]
        proba  = model.predict_proba(scaled)[0]
        top3   = np.argsort(proba)[::-1][:3]
        rec    = le.inverse_transform([pred])[0]
        conf   = round(proba[pred] * 100, 1)

        out  = f"🌱 BEST CROP: {rec.upper()} ({conf}% confidence)\n\n"
        out += "Also suitable: " + ", ".join(
            f"{le.inverse_transform([i])[0]} ({round(proba[i]*100,1)}%)"
            for i in top3[1:]
        ) + "\n"
        if rec in CROP_CARE:
            c = CROP_CARE[rec]
            out += (
                f"\nWATER: {c['water']}\n"
                f"FERTILIZER: {c['fertilizer']}\n"
                f"SEASON: {c['season']}\n"
                f"PESTS: {c['pests']}\n"
                f"YIELD: {c['yield']}"
            )
        return out

    elif crop and crop in CROP_CARE:
        c = CROP_CARE[crop]
        return (
            f"🌱 CROP CARE: {crop.upper()}\n\n"
            f"WATER: {c['water']}\n"
            f"FERTILIZER: {c['fertilizer']}\n"
            f"SEASON: {c['season']}\n"
            f"PESTS: {c['pests']}\n"
            f"YIELD: {c['yield']}"
        )
    return (
        "Provide soil values:\n"
        "N=90 P=42 K=43 temperature=25 humidity=80 ph=6.5 rainfall=200\n\n"
        "Free soil test: Krishi Vigyan Kendra (KVK)\n"
        "TN Helpline: 1800-425-1551"
    )


# ── 5c. Weather advisory ───────────────────────────────────────────────────────
def get_weather(text: str) -> str:
    for cond in ["rain", "drought", "heat", "cold", "wind"]:
        if cond in text.lower():
            return f"🌦️ WEATHER ADVISORY\n\n{WEATHER_ADVICE[cond]}"
    return f"🌦️ WEATHER ADVISORY\n\n{WEATHER_ADVICE['rain']}"


# ── 5d. Pest advisory ──────────────────────────────────────────────────────────
def get_pest(crop) -> str:
    return (
        f"🐛 PEST CONTROL: {(crop or 'YOUR CROP').upper()}\n\n"
        "IMMEDIATE ACTION:\n"
        "1. Sucking pests (aphids, whitefly): Neem oil 5 ml per litre water\n"
        "2. Chewing pests (caterpillar, borer): Spinosad spray\n"
        "3. Mites: Abamectin miticide\n\n"
        "ORGANIC: Neem oil · Yellow sticky traps · Beauveria bassiana\n\n"
        "PREVENTION: Scout crop twice a week. Remove infested plants."
    )


# ── 5e. Soil advisory ─────────────────────────────────────────────────────────
def get_soil(text: str) -> str:
    t = text.lower()
    if "acidic" in t or "low ph" in t:
        return (
            "🏔️ SOIL ADVISORY\n\n"
            "Soil too acidic.\n"
            "Apply agricultural lime 2–4 tonnes/hectare.\n"
            "Retest after 3 months."
        )
    if "alkaline" in t:
        return "🏔️ SOIL ADVISORY\n\nSoil too alkaline.\nApply gypsum or sulphur. Add organic compost."
    if "nitrogen" in t:
        return "🏔️ SOIL ADVISORY\n\nNitrogen deficiency.\nApply urea at 50–100 kg/hectare in 2–3 splits."
    return (
        "🏔️ SOIL ADVISORY\n\n"
        "Get FREE soil test at Krishi Vigyan Kendra (KVK).\n"
        "Tamil Nadu Helpline: 1800-425-1551 (Toll Free)"
    )


# ── 6. Translation ─────────────────────────────────────────────────────────────
def translate_text(text: str, lang: str) -> str:
    if lang == "en" or not TRANSLATE_OK:
        return text
    try:
        return GoogleTranslator(source="en", target=lang).translate(text[:4000])
    except Exception:
        return text


# ── 7. Text-to-speech ──────────────────────────────────────────────────────────
def speak_text(text: str, lang: str):
    if not TTS_OK:
        return None
    try:
        tts = gTTS(text=text[:500], lang=lang, slow=False)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tmp.name)
        return tmp.name
    except Exception:
        return None


# ── Main process function ──────────────────────────────────────────────────────
def process(text: str, lang_choice: str):
    """
    Parameters
    ----------
    text        : user query (any supported language)
    lang_choice : key from LANG_MAP

    Returns
    -------
    (english_advice, translated_display, audio_path)
    """
    lang   = LANG_MAP.get(lang_choice) or detect_lang(text)
    intent = classify_intent(text)
    crop   = extract_crop(text)
    params = extract_params(text)

    if   intent == "disease": advice = get_disease_advice(text, crop)
    elif intent == "crop":    advice = get_crop_advice(params, crop)
    elif intent == "weather": advice = get_weather(text)
    elif intent == "pest":    advice = get_pest(crop)
    elif intent == "soil":    advice = get_soil(text)
    else:
        advice = (
            "🌾 CROP ADVISORY SYSTEM\n\n"
            "I can help with:\n"
            "1. DISEASE  — describe symptoms\n"
            "2. CROP     — give N, P, K, temp, humidity, pH, rainfall values\n"
            "3. WEATHER  — ask about rain / drought / heat / cold\n"
            "4. PEST     — describe insect problem\n"
            "5. SOIL     — ask about pH or fertilizer\n\n"
            "Ask in Tamil, Hindi, Telugu, Kannada, or English!"
        )

    trans   = translate_text(advice, lang)
    audio   = speak_text(trans[:400], lang)
    name    = LANG_NAMES.get(lang, "English")
    display = f"[{name}]\n\n{trans}" if trans != advice else f"[English]\n\n{advice}"
    return advice, display, audio
