#!/usr/bin/env python3
# =========================================================
# Model  403: Air Pollution Risk Classifier
# Domain : Environment & Agriculture
# File   : air_pollution_risk_classifier.onnx
# Output : pollution_risk_score
# =========================================================
# Classifies whether outdoor air quality poses a significant health risk from five AQI component signals.
#
# Input features (shape [1, 5]):
#   [0] pm25_norm                      — PM2.5 µg/m³ / 150
#   [1] no2_norm                       — NO2 ppb / 200
#   [2] ozone_norm                     — O3 ppb / 100
#   [3] co_norm                        — CO ppm / 9
#   [4] wind_dilution_inv              — 1 - wind_speed_ms / 10
#
# Score < 0.5 → SAFE AIR QUALITY ✅
# Score ≥ 0.5 → HAZARDOUS AIR ⚠️
#
# Run : py run_air_pollution_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "air_pollution_risk_classifier.onnx")

print(f"\nLoading air_pollution_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HAZARDOUS AIR ⚠️" if score >= 0.5 else "SAFE AIR QUALITY ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Air Pollution Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Clean countryside", "values": [0.0, 0.0, 0.1, 0.0, 0.3], "expected": "SAFE"},
    {"label": "Industrial smog", "values": [0.9, 0.8, 0.7, 0.6, 0.8], "expected": "HAZARDOUS"},
    {"label": "Moderate urban", "values": [0.4, 0.4, 0.4, 0.2, 0.5], "expected": "HAZARDOUS"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: pm25_norm, no2_norm, ozone_norm, co_norm, wind_dilution_inv\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
