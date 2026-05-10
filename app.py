# -*- coding: utf-8 -*-
"""
Multilingual Crop Advisory System
==================================
AI-powered crop advisory for Indian farmers.
Supports: Tamil · Hindi · Telugu · Kannada · Malayalam · English

Modules:
  1. ASR   — OpenAI Whisper (voice → text)
  2. NLP   — Multilingual intent classifier
  3. ML    — Random Forest crop recommendation (22 crops)
  4. TTS   — gTTS text-to-speech in 6 languages
"""

import gradio as gr
from src.advisor import process, LANG_MAP, LANG_LIST

# ── Example queries ────────────────────────────────────────────────────────────
EXAMPLES = [
    "My tomato leaves have yellow spots and are wilting",
    "N=90 P=42 K=43 temperature=25 humidity=80 ph=6.5 rainfall=200",
    "Heavy rain tomorrow what should I do to protect crops",
    "Insects attacking my cotton crop what to spray",
    "My soil pH is too acidic what fertilizer to use",
    "என் தக்காளி பயிரில் நோய் உள்ளது என்ன செய்வது",
    "मेरी फसल में कीड़े लग रहे हैं क्या करूं",
    "మా వరి పంటలో పసుపు మచ్చలు వస్తున్నాయి",
]


# ── Gradio handlers ────────────────────────────────────────────────────────────
def text_handler(text, lang):
    if not text or not text.strip():
        return "Please type your question.", "[No input]", None
    return process(text.strip(), lang)


def soil_handler(N, P, K, temp, hum, ph, rain, lang):
    query = (
        f"crop recommendation N={N} P={P} K={K} "
        f"temperature={temp} humidity={hum} ph={ph} rainfall={rain}"
    )
    adv, trans, _ = process(query, lang)
    return adv


# ── UI ─────────────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="🌾 Multilingual Crop Advisory System",
    theme=gr.themes.Soft(primary_hue="green"),
) as demo:

    gr.HTML("""
    <div style="text-align:center;padding:24px 0 12px;">
      <h1 style="font-size:28px;font-weight:600;margin-bottom:6px;">
        🌾 Multilingual Crop Advisory System
      </h1>
      <p style="color:#666;font-size:14px;margin-bottom:12px;">
        Ask in Tamil · Hindi · Telugu · Kannada · English
      </p>
      <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;">
        <span style="background:#E1F5EE;color:#085041;padding:4px 12px;border-radius:12px;font-size:12px;">🔬 Disease Detection</span>
        <span style="background:#EEEDFE;color:#3C3489;padding:4px 12px;border-radius:12px;font-size:12px;">🌱 Crop Recommendation</span>
        <span style="background:#FAEEDA;color:#633806;padding:4px 12px;border-radius:12px;font-size:12px;">🌦️ Weather Advisory</span>
        <span style="background:#FAECE7;color:#712B13;padding:4px 12px;border-radius:12px;font-size:12px;">🐛 Pest Control</span>
        <span style="background:#E6F1FB;color:#0C447C;padding:4px 12px;border-radius:12px;font-size:12px;">🏔️ Soil Management</span>
      </div>
    </div>
    """)

    with gr.Tabs():

        # ── Tab 1: Text Query ──────────────────────────────────────────────────
        with gr.Tab("💬 Ask by Typing"):
            with gr.Row():
                with gr.Column(scale=3):
                    q_in = gr.Textbox(
                        label="Your Question (any language)",
                        placeholder=(
                            "e.g. My tomato leaves have yellow spots / "
                            "என் பயிரில் நோய் உள்ளது / मेरी फसल में कीड़े हैं"
                        ),
                        lines=3,
                    )
                    l_in = gr.Dropdown(LANG_LIST, value="Auto-detect", label="Response Language")
                    btn  = gr.Button("🔍 Get Advice", variant="primary", size="lg")

                with gr.Column(scale=1):
                    gr.HTML("<p style='font-size:13px;color:#666;font-weight:500;margin-bottom:6px;'>Click any example:</p>")
                    for ex in EXAMPLES:
                        short = ex[:46] + "…" if len(ex) > 46 else ex
                        gr.Button(short, size="sm").click(lambda x=ex: x, outputs=q_in)

            with gr.Row():
                eng_out   = gr.Textbox(label="📋 Advisory in English",        lines=12, interactive=False)
                trans_out = gr.Textbox(label="🗣️ Advisory in Your Language",  lines=12, interactive=False)

            audio_out = gr.Audio(
                label="🔊 Voice Response — Hear advice in your language!",
                interactive=False,
            )

            btn.click(
                fn=text_handler,
                inputs=[q_in, l_in],
                outputs=[eng_out, trans_out, audio_out],
            )

        # ── Tab 2: Soil Crop Finder ────────────────────────────────────────────
        with gr.Tab("🧪 Soil Crop Finder"):
            gr.HTML(
                "<p style='color:#666;font-size:14px;padding:8px 0;'>"
                "Enter soil test values → ML model finds best crop (92.5%+ accuracy)</p>"
            )

            with gr.Row():
                with gr.Column():
                    gr.HTML("<p style='font-weight:500;margin-bottom:6px;'>Soil Nutrients</p>")
                    sN  = gr.Slider(0,   140, value=90,  label="Nitrogen (N) — kg/ha",    step=1)
                    sP  = gr.Slider(0,   145, value=42,  label="Phosphorus (P) — kg/ha",  step=1)
                    sK  = gr.Slider(0,   205, value=43,  label="Potassium (K) — kg/ha",   step=1)
                    sPH = gr.Slider(3.5, 9.5, value=6.5, label="Soil pH",                 step=0.1)
                with gr.Column():
                    gr.HTML("<p style='font-weight:500;margin-bottom:6px;'>Climate Conditions</p>")
                    sT  = gr.Slider(8,   43,  value=25,  label="Temperature (°C)",    step=1)
                    sH  = gr.Slider(14,  100, value=70,  label="Humidity (%)",         step=1)
                    sR  = gr.Slider(20,  300, value=150, label="Annual Rainfall (mm)", step=5)
                    sL  = gr.Dropdown(LANG_LIST, value="English", label="Language")

            gr.Button("🌱 Find Best Crop for My Field", variant="primary", size="lg").click(
                fn=soil_handler,
                inputs=[sN, sP, sK, sT, sH, sR, sL],
                outputs=gr.Textbox(label="Crop Recommendation Result", lines=16, interactive=False),
            )

            gr.HTML("""
            <div style='margin-top:16px;background:#EEEDFE;border-radius:12px;padding:14px;'>
              <p style='font-weight:500;color:#3C3489;margin-bottom:4px;'>FREE soil test in Tamil Nadu:</p>
              <p style='color:#534AB7;font-size:13px;'>
                Visit nearest Krishi Vigyan Kendra (KVK)<br>
                Helpline: <b>1800-425-1551</b> (Toll Free)
              </p>
            </div>
            """)

        # ── Tab 3: About ───────────────────────────────────────────────────────
        with gr.Tab("ℹ️ About"):
            gr.HTML("""
            <div style='max-width:640px;margin:0 auto;padding:20px;'>
              <h2 style='color:#085041;'>Multilingual Voice-Based Crop Advisory System</h2>
              <p style='color:#444;font-size:14px;line-height:1.7;'>
                AI system helping Indian farmers get expert crop advice in their
                own language — breaking the language barrier affecting 600M+ farmers.
              </p>
              <div style='display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:16px;'>
                <div style='background:#E1F5EE;border-radius:12px;padding:14px;'>
                  <p style='font-weight:500;color:#085041;margin-bottom:4px;'>Module 1 — ASR</p>
                  <p style='font-size:12px;color:#0F6E56;'>OpenAI Whisper converts farmer voice to text in Tamil, Hindi, Telugu</p>
                </div>
                <div style='background:#EEEDFE;border-radius:12px;padding:14px;'>
                  <p style='font-weight:500;color:#3C3489;margin-bottom:4px;'>Module 2 — NLP</p>
                  <p style='font-size:12px;color:#534AB7;'>Multilingual intent classifier for disease, crop, weather, pest, soil</p>
                </div>
                <div style='background:#FAEEDA;border-radius:12px;padding:14px;'>
                  <p style='font-weight:500;color:#633806;margin-bottom:4px;'>Module 3 — ML Advisory</p>
                  <p style='font-size:12px;color:#854F0B;'>Random Forest · 22 crops · 25+ diseases · 92.5%+ accuracy</p>
                </div>
                <div style='background:#FAECE7;border-radius:12px;padding:14px;'>
                  <p style='font-weight:500;color:#712B13;margin-bottom:4px;'>Module 4 — TTS</p>
                  <p style='font-size:12px;color:#993C1D;'>gTTS speaks advice in Tamil, Hindi, Telugu, Kannada, Malayalam</p>
                </div>
              </div>
              <h3 style='color:#085041;margin-top:20px;'>Tech Stack</h3>
              <p style='color:#444;font-size:13px;'>
                Python · OpenAI Whisper · scikit-learn · gTTS · deep-translator · Gradio
              </p>
              <h3 style='color:#085041;margin-top:12px;'>Datasets</h3>
              <p style='color:#444;font-size:13px;'>
                AI4Bharat IndicVoices (Tamil/Hindi/Telugu speech) ·
                Custom crop dataset (22 crops, 11,000 rows) ·
                Plant disease knowledge base (25+ diseases)
              </p>
              <h3 style='color:#085041;margin-top:12px;'>Supported Languages</h3>
              <p style='color:#444;font-size:13px;'>
                Tamil · Hindi · Telugu · Kannada · Malayalam · English
              </p>
            </div>
            """)

    gr.HTML("""
    <div style='text-align:center;margin-top:16px;padding-top:12px;border-top:1px solid #eee;'>
      <p style='color:#aaa;font-size:11px;'>
        Built for Indian farmers · 6 languages · 100% free · Data: AI4Bharat + PlantVillage
      </p>
    </div>
    """)


if __name__ == "__main__":
    print("🚀 Launching Crop Advisory App...")
    demo.launch(share=True)
