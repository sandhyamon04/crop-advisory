# -*- coding: utf-8 -*-
"""
knowledge_base.py
=================
Static knowledge databases used by the advisory engine:
  - DISEASE_DB      : 6 common crop diseases with treatment/prevention
  - CROP_CARE       : Water/fertilizer/season/pest/yield data for 14 crops
  - WEATHER_ADVICE  : Advisory text for 5 weather events
  - CROPS_PARAMS    : Soil/climate parameter ranges for 22 crops (used for ML data gen)
"""

# ── Disease database ──────────────────────────────────────────────────────────
DISEASE_DB = {
    "tomato_early": {
        "name":       "Tomato Early Blight",
        "severity":   "🔴 High",
        "cause":      "Fungal (Alternaria solani)",
        "treatment":  "Apply copper fungicide. Remove infected leaves immediately.",
        "prevention": "Crop rotation every 2 years. Avoid overhead watering.",
    },
    "tomato_late": {
        "name":       "Tomato Late Blight",
        "severity":   "🚨 Critical",
        "cause":      "Water mold (Phytophthora infestans)",
        "treatment":  "Apply metalaxyl fungicide. Destroy infected plants.",
        "prevention": "Use resistant varieties. Avoid wet foliage.",
    },
    "rice_brown": {
        "name":       "Rice Brown Spot",
        "severity":   "🔴 High",
        "cause":      "Fungal (Cochliobolus miyabeanus)",
        "treatment":  "Apply propiconazole fungicide.",
        "prevention": "Balanced fertilizer. Treat seeds before sowing.",
    },
    "wheat_rust": {
        "name":       "Wheat Leaf Rust",
        "severity":   "🔴 High",
        "cause":      "Fungal (Puccinia triticina)",
        "treatment":  "Apply triadimefon at first sign.",
        "prevention": "Use rust-resistant varieties.",
    },
    "potato_blight": {
        "name":       "Potato Late Blight",
        "severity":   "🚨 Critical",
        "cause":      "Water mold (Phytophthora infestans)",
        "treatment":  "Apply metalaxyl. Destroy infected plants.",
        "prevention": "Avoid waterlogging. Use resistant varieties.",
    },
    "corn_blight": {
        "name":       "Maize Northern Leaf Blight",
        "severity":   "🔴 High",
        "cause":      "Fungal (Exserohilum turcicum)",
        "treatment":  "Apply strobilurin fungicide.",
        "prevention": "Crop rotation. Resistant varieties.",
    },
}

# ── Crop care database ────────────────────────────────────────────────────────
CROP_CARE = {
    "rice":      {"water":      "4-6 cm standing water. Drain 1 week before harvest.",
                  "fertilizer": "120 kg N + 60 kg P + 60 kg K per hectare.",
                  "season":     "Kharif: June–July. Rabi: Nov–Dec in Tamil Nadu.",
                  "pests":      "Stem borer, leaf folder, brown planthopper.",
                  "yield":      "4–6 tonnes/hectare."},
    "tomato":    {"water":      "Drip irrigation. 400–600 mm total.",
                  "fertilizer": "150 kg N + 60 kg P + 60 kg K per hectare.",
                  "season":     "June–August or October–November in Tamil Nadu.",
                  "pests":      "Whitefly, aphids, fruit borer.",
                  "yield":      "25–35 tonnes/hectare."},
    "wheat":     {"water":      "4–5 irrigations. Critical at crown root and flowering.",
                  "fertilizer": "120 kg N + 60 kg P + 40 kg K per hectare.",
                  "season":     "Rabi: Sow Oct–Nov. Harvest March–April.",
                  "pests":      "Aphids, brown mite.",
                  "yield":      "4–5 tonnes/hectare."},
    "maize":     {"water":      "500–800 mm. Critical at tasseling stage.",
                  "fertilizer": "150 kg N + 75 kg P + 75 kg K per hectare.",
                  "season":     "Kharif: June–July.",
                  "pests":      "Fall armyworm, stem borer.",
                  "yield":      "6–8 tonnes/hectare."},
    "cotton":    {"water":      "700–1300 mm. Sensitive to waterlogging.",
                  "fertilizer": "180 kg N + 90 kg P + 60 kg K per hectare.",
                  "season":     "Kharif: Sow May–June.",
                  "pests":      "Bollworm, whitefly, thrips.",
                  "yield":      "1.5–2.5 tonnes/hectare."},
    "banana":    {"water":      "1200–2200 mm. Very sensitive to drought.",
                  "fertilizer": "200 g N + 100 g P + 300 g K per plant/year.",
                  "season":     "Plant year-round. Avoid extreme heat.",
                  "pests":      "Sigatoka, Panama wilt, banana weevil.",
                  "yield":      "25–40 kg per plant."},
    "sugarcane": {"water":      "Irrigate every 7–10 days.",
                  "fertilizer": "250 kg N + 60 kg P + 120 kg K per hectare/year.",
                  "season":     "Plant January–February or June–July.",
                  "pests":      "Internode borer, red rot.",
                  "yield":      "80–100 tonnes/hectare."},
    "groundnut": {"water":      "500–700 mm. Critical during pod development.",
                  "fertilizer": "20 kg N + 60 kg P + 30 kg K per hectare.",
                  "season":     "Kharif: June–July. Rabi: Nov–Dec.",
                  "pests":      "Leaf miner, bud necrosis.",
                  "yield":      "2–3 tonnes/hectare."},
    "mango":     {"water":      "Irrigation critical at flowering and fruit set.",
                  "fertilizer": "1 kg N + 0.5 kg P + 1 kg K per tree per year.",
                  "season":     "Flowers Jan–Feb. Harvest May–July.",
                  "pests":      "Mango hopper, fruit fly, powdery mildew.",
                  "yield":      "100–200 fruits per tree."},
    "coconut":   {"water":      "Irrigate every 7 days in dry season.",
                  "fertilizer": "500 g N + 320 g P + 1200 g K per palm per year.",
                  "season":     "Plant June–December.",
                  "pests":      "Rhinoceros beetle, red palm weevil.",
                  "yield":      "80–100 nuts per palm per year."},
    "potato":    {"water":      "Regular irrigation. Avoid waterlogging.",
                  "fertilizer": "150 kg N + 100 kg P + 100 kg K per hectare.",
                  "season":     "Rabi: Oct–Nov sowing.",
                  "pests":      "Late blight, aphids, tuber moth.",
                  "yield":      "20–25 tonnes/hectare."},
    "chickpea":  {"water":      "Minimal. 1–2 irrigations only.",
                  "fertilizer": "20 kg N + 60 kg P per hectare.",
                  "season":     "Rabi: Oct–Nov.",
                  "pests":      "Pod borer, aphids.",
                  "yield":      "1–1.5 tonnes/hectare."},
    "coffee":    {"water":      "1500–2000 mm annual rainfall ideal.",
                  "fertilizer": "100 kg N + 50 kg P + 100 kg K per hectare.",
                  "season":     "Harvest Nov–Feb.",
                  "pests":      "White stem borer, berry borer.",
                  "yield":      "1–2 tonnes/hectare."},
}

# ── Weather advisory ──────────────────────────────────────────────────────────
WEATHER_ADVICE = {
    "rain":    "Ensure field drainage. Postpone fertilizer 2–3 days. Check for fungal disease after rain.",
    "drought": "Prioritize irrigation at critical crop stages. Apply mulch to conserve soil moisture.",
    "heat":    "Increase irrigation frequency. Irrigate in evening. White-wash fruit trees.",
    "cold":    "Cover crops with plastic mulch. Avoid irrigation before frost.",
    "wind":    "Stake tall crops. Delay pesticide spraying. Check irrigation pipes.",
}

# ── Crop parameter ranges for synthetic dataset generation ────────────────────
CROPS_PARAMS = {
    "rice":        dict(N=(60, 100),  P=(40, 60),   K=(40, 60),   temp=(20, 30), hum=(70, 90), ph=(5.5, 7.0), rain=(150, 250)),
    "maize":       dict(N=(70, 120),  P=(40, 70),   K=(40, 70),   temp=(20, 30), hum=(55, 75), ph=(5.5, 7.5), rain=(60, 110)),
    "tomato":      dict(N=(80, 130),  P=(40, 70),   K=(30, 60),   temp=(20, 30), hum=(60, 80), ph=(6.0, 7.0), rain=(60, 120)),
    "wheat":       dict(N=(80, 120),  P=(40, 60),   K=(30, 50),   temp=(15, 25), hum=(40, 65), ph=(6.0, 7.5), rain=(50, 100)),
    "cotton":      dict(N=(100, 140), P=(40, 80),   K=(40, 60),   temp=(24, 35), hum=(55, 75), ph=(6.0, 8.0), rain=(60, 110)),
    "banana":      dict(N=(80, 120),  P=(60, 90),   K=(40, 60),   temp=(25, 35), hum=(75, 95), ph=(5.5, 7.0), rain=(100, 200)),
    "mango":       dict(N=(10, 30),   P=(10, 30),   K=(10, 30),   temp=(24, 32), hum=(45, 65), ph=(5.5, 7.5), rain=(90, 160)),
    "coconut":     dict(N=(5, 30),    P=(5, 30),    K=(5, 30),    temp=(25, 35), hum=(85, 96), ph=(5.0, 8.0), rain=(150, 250)),
    "groundnut":   dict(N=(10, 30),   P=(40, 70),   K=(15, 40),   temp=(25, 35), hum=(50, 75), ph=(5.5, 7.5), rain=(50, 100)),
    "sugarcane":   dict(N=(120, 160), P=(40, 70),   K=(80, 120),  temp=(25, 35), hum=(65, 85), ph=(6.0, 7.5), rain=(100, 200)),
    "chickpea":    dict(N=(10, 40),   P=(60, 90),   K=(60, 90),   temp=(15, 25), hum=(20, 40), ph=(6.0, 8.0), rain=(30, 60)),
    "lentil":      dict(N=(10, 30),   P=(50, 80),   K=(10, 30),   temp=(15, 25), hum=(55, 75), ph=(6.0, 8.0), rain=(35, 60)),
    "papaya":      dict(N=(40, 70),   P=(10, 40),   K=(10, 40),   temp=(25, 35), hum=(90, 97), ph=(6.0, 7.5), rain=(150, 250)),
    "grapes":      dict(N=(10, 30),   P=(10, 30),   K=(10, 30),   temp=(8, 30),  hum=(75, 85), ph=(5.5, 8.0), rain=(50, 80)),
    "watermelon":  dict(N=(80, 130),  P=(60, 90),   K=(40, 60),   temp=(24, 32), hum=(75, 85), ph=(5.5, 7.0), rain=(40, 70)),
    "orange":      dict(N=(0, 20),    P=(0, 20),    K=(0, 20),    temp=(10, 30), hum=(85, 95), ph=(6.0, 7.5), rain=(100, 200)),
    "coffee":      dict(N=(80, 130),  P=(60, 90),   K=(15, 35),   temp=(15, 28), hum=(55, 75), ph=(6.0, 7.5), rain=(150, 250)),
    "jute":        dict(N=(50, 90),   P=(10, 40),   K=(10, 40),   temp=(24, 35), hum=(70, 90), ph=(6.0, 7.5), rain=(150, 250)),
    "mungbean":    dict(N=(10, 30),   P=(30, 60),   K=(10, 30),   temp=(25, 35), hum=(55, 75), ph=(6.0, 8.0), rain=(60, 100)),
    "kidneybeans": dict(N=(10, 30),   P=(60, 100),  K=(20, 40),   temp=(15, 25), hum=(55, 65), ph=(5.5, 7.0), rain=(100, 150)),
    "apple":       dict(N=(0, 20),    P=(0, 20),    K=(0, 30),    temp=(20, 24), hum=(92, 97), ph=(5.5, 7.0), rain=(100, 130)),
    "potato":      dict(N=(80, 120),  P=(40, 70),   K=(40, 70),   temp=(15, 25), hum=(60, 80), ph=(5.0, 7.0), rain=(60, 120)),
}
