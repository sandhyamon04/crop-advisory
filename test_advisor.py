# -*- coding: utf-8 -*-
"""
tests/test_advisor.py
=====================
Unit tests for the advisor engine (no ML models required for most tests).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from advisor import (
    detect_lang,
    classify_intent,
    extract_crop,
    extract_params,
    get_disease_advice,
    get_weather,
    get_pest,
    get_soil,
)


# ── Language detection ──────────────────────────────────────────────────────
class TestDetectLang:
    def test_tamil(self):
        assert detect_lang("என் தக்காளி பயிரில் நோய் உள்ளது") == "ta"

    def test_hindi(self):
        assert detect_lang("मेरी फसल में कीड़े लग रहे हैं") == "hi"

    def test_telugu(self):
        assert detect_lang("మా వరి పంటలో పసుపు మచ్చలు") == "te"

    def test_english(self):
        assert detect_lang("My tomato has yellow spots") == "en"


# ── Intent classification ───────────────────────────────────────────────────
class TestClassifyIntent:
    def test_disease(self):
        assert classify_intent("yellow spots and blight on leaves") == "disease"

    def test_crop(self):
        assert classify_intent("which crop should I grow N=90 P=42") == "crop"

    def test_weather(self):
        assert classify_intent("Heavy rain tomorrow what to do") == "weather"

    def test_pest(self):
        assert classify_intent("aphids attacking my cotton crop") == "pest"

    def test_soil(self):
        assert classify_intent("my soil pH is too acidic") == "soil"

    def test_general(self):
        assert classify_intent("hello how are you") == "general"


# ── Crop extraction ─────────────────────────────────────────────────────────
class TestExtractCrop:
    def test_english(self):
        assert extract_crop("my tomato plants are sick") == "tomato"

    def test_tamil(self):
        assert extract_crop("என் தக்காளி நோய்") == "tomato"

    def test_hindi(self):
        assert extract_crop("धान की फसल") == "rice"

    def test_none(self):
        assert extract_crop("general farming question") is None


# ── Param extraction ────────────────────────────────────────────────────────
class TestExtractParams:
    def test_full_params(self):
        text   = "N=90 P=42 K=43 temperature=25 humidity=80 ph=6.5 rainfall=200"
        params = extract_params(text)
        assert params["N"]           == 90.0
        assert params["P"]           == 42.0
        assert params["K"]           == 43.0
        assert params["temperature"] == 25.0
        assert params["humidity"]    == 80.0
        assert params["ph"]          == 6.5
        assert params["rainfall"]    == 200.0

    def test_partial_params(self):
        params = extract_params("n=120 p=60")
        assert params.get("N") == 120.0
        assert params.get("P") == 60.0
        assert "K" not in params


# ── Advisory functions ──────────────────────────────────────────────────────
class TestAdvisories:
    def test_disease_tomato(self):
        out = get_disease_advice("yellow spots on tomato", "tomato")
        assert "DISEASE" in out
        assert "tomato" in out.lower()

    def test_disease_wheat(self):
        out = get_disease_advice("rust on wheat crop", "wheat")
        assert "Rust" in out or "DISEASE" in out

    def test_weather_rain(self):
        out = get_weather("heavy rain tomorrow")
        assert "WEATHER" in out
        assert "drainage" in out.lower()

    def test_pest_generic(self):
        out = get_pest(None)
        assert "PEST" in out
        assert "Neem" in out

    def test_soil_acidic(self):
        out = get_soil("my soil is too acidic low ph")
        assert "lime" in out.lower()

    def test_soil_alkaline(self):
        out = get_soil("soil is alkaline")
        assert "alkaline" in out.lower()


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
