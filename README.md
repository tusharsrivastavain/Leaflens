# LeafLens 🍃

Photograph a crop leaf, get the likely disease and what to do next as text **and Hindi/English voice**.
Runs on a quantized 2.53 MB TFLite MobileNetV2 model with pre-generated MP3 voice files, so inference and voice playback work **fully offline** at the demo.

Built for the Neural Nexus AI/ML Hackathon (Sustainability theme).

## How it works

```
Leaf photo -> MobileNetV2 (TFLite, 2.53 MB, dynamic-range quantized)
           -> top-3 classes + confidence
           -> confidence gate (<60% => ask user to retake + show _default advice)
           -> bilingual advice lookup (data/advice.json)
           -> Hindi/English voice (cached MP3 in audio/, gTTS fallback when online)
           -> Streamlit UI + optional local feedback log (data/feedback_log.csv)
```

## Real Results

Trained on the **17 Tomato, Potato, and Maize classes** from the official [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (`raw/color/`, **24,164 images**: 19,332 train / 4,832 validation; crop scope chosen to fit laptop CPU compute and cover three core Indian staple crops with healthy classes for every crop).

For real-world robustness, we evaluated on **18 held-out field photos** from the `test/` split of [PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) (CC BY 4.0, natural lighting and cluttered backgrounds; cited individually in [`docs/field_test_sources.md`](docs/field_test_sources.md)). We then trained a field-adapted model mixing PlantVillage with **1,226 images** from PlantDoc `train/` (sampled at weight `0.25`, with **3 exact-hash duplicates against the held-out test set caught and dropped** before training).

### Baseline vs. Field-Adapted Model (shipped in `models/`)

| Metric | Baseline (PlantVillage only) | Adapted (PV + PlantDoc `train/` @ 0.25) |
| --- | ---: | ---: |
| PlantVillage val accuracy (n=4,832) | `0.9272` | `0.9149` |
| PlantVillage macro F1 | `0.9106` | `0.8920` |
| PlantVillage weighted F1 | `0.9261` | `0.9131` |
| Field photos top-1 (n=18) | `7/18 (0.3889)` | `7/18 (0.3889)` |
| Field photos top-3 (n=18) | `10/18 (0.5556)` | **`16/18 (0.8889)`** |
| Low-confidence `<60%` gated | `2/18` | `8/18` |
| Accepted accuracy (`conf >= 60%`) | `5/16 (0.3125)` | **`5/10 (0.5000)`** |
| Domain gap (PV val - field top-1) | `0.5383` (53.83 pp) | `0.5261` (52.61 pp) |

The field-adapted model is shipped in `models/leaflens.tflite` because it lifts field top-3 recall by **+33.33 percentage points** (`10/18 -> 16/18`) and improves confidence calibration on cluttered photos (`5/16 -> 5/10` accepted accuracy) with only a 1.23 pp drop on PlantVillage validation.

### TFLite Quantization Verification (n=300 validation images)

| Metric | Value |
| --- | --- |
| Keras model size (`models/leaflens.keras`) | `23.38 MB` |
| TFLite model size (`models/leaflens.tflite`) | **`2.53 MB` (9.25× smaller)** |
| Top-1 agreement (Keras vs TFLite) | **`296/300 (0.9867)`** |
| Keras subset accuracy / TFLite subset accuracy | `0.9333` / `0.9333` |
| Runtime fallback verified | `tensorflow.lite.python.interpreter` |

### Top 5 Most-Confused Validation Pairs (shipped model)

1. `Maize - Gray leaf spot` → `Maize - Northern Leaf Blight` (**21**)
2. `Tomato - Spider mites` → `Tomato - Target Spot` (**19**)
3. `Tomato - Target Spot` → `Tomato - healthy` (**19**)
4. `Tomato - Early blight` → `Tomato - Septoria leaf spot` (**18**)
5. `Tomato - Early blight` → `Tomato - Bacterial spot` (**16**)

### Evaluation Plots

![Baseline vs Field-Adapted Robustness](docs/field_robustness_comparison.png)
![Per-Class Validation F1](docs/per_class_f1.png)
![Validation Confusion Matrix](docs/confusion_matrix.png)

> **App screenshot**: Live browser automation was not available in the build environment (`chrome_devtools` MCP unavailable). After running `streamlit run app.py`, capture a screenshot and save it to `docs/app_screenshot.png` to display here.

## Setup

Python `3.11` is recommended (`tensorflow==2.18.1` requires Python `>=3.10`).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Offline Demo (using included `models/leaflens.tflite`)

Pre-generate cached Hindi & English voice files **once while online** (`audio/` is gitignored):

```bash
python src/generate_audio.py
```

Then run completely offline:

```bash
streamlit run app.py
```

Quick CLI inference test:

```bash
python src/infer.py tests/field_photos/14_Potato___Late_blight.jpg
```

Run tests:

```bash
pytest tests/test_leaflens.py -v
```

### Optional: Run with Docker

Ensure `audio/` has been generated first, then:

```bash
docker build -t leaflens .
docker run -p 8501:8501 leaflens
```

## Reproducing Training & Evaluation

1. Arrange PlantVillage (17 tomato, potato, maize classes) under `data/plantvillage/<ClassName>/*.jpg`, matching keys in `data/advice.json`.
2. Optional field adaptation: arrange PlantDoc `train/` (deduplicated against `tests/field_photos/`) under `data/plantdoc/train/<ClassName>/*.jpg`.
3. Train (baseline or adapted):
   ```bash
   # Baseline
   python src/train.py --data data/plantvillage --epochs 3 --fine-tune-epochs 2 --batch-size 32

   # Field-adapted (shipped model)
   python src/train.py --data data/plantvillage --extra-train data/plantdoc/train --extra-weight 0.25 --epochs 3 --fine-tune-epochs 2 --batch-size 32
   ```
4. Evaluate & generate plots:
   ```bash
   python src/evaluate.py --data data/plantvillage --model models/leaflens.keras --docs docs
   ```
5. Export quantized TFLite & verify Keras agreement:
   ```bash
   python src/export_tflite.py
   python src/verify_tflite.py --num-images 300
   ```
6. Evaluate on held-out real field photos:
   ```bash
   python src/eval_field.py --tflite models/leaflens.tflite
   ```

## 60-Second Hackathon Demo Script

1. **Hook (10s)**: "Smallholder farmers lose crops when early leaf disease goes unnoticed — and rural fields often have weak internet and English-only apps. LeafLens runs fully offline on a 2.53 MB model and speaks Hindi advice."
2. **High-confidence demo (20s)**: Turn Wi-Fi off. Keep **हिन्दी** selected, upload `tests/field_photos/11_Tomato___Tomato_Yellow_Leaf_Curl_Virus.jpg` (or `16_Corn_maize___Common_rust_.jpg`). Point out the Hindi disease name, confidence bar, non-prescriptive steps mentioning KVK, and click play on the **cached Hindi MP3**. Toggle to **English** to show instant bilingual switching.
3. **Safety gate demo (15s)**: Upload `tests/field_photos/01_Tomato___Late_blight.jpg` (cluttered leaf, `<60%` confidence). Show the yellow retake warning and `_default` safe guidance — then open **Other possibilities** to show top-3 recall.
4. **Honesty & next steps (15s)**: Show `docs/field_robustness_comparison.png`. State honestly: PlantVillage validation is **91.49%**, while real-field top-1 is **38.89%** (top-3 **88.89%**). Point out the **Known limits** line and the **Did we get it right?** feedback logger for collecting field data safely.

## Important Limitations

- **Domain shift**: PlantVillage uses plain backgrounds; real-field top-1 accuracy drops by 52.61 pp on cluttered PlantDoc test photos (`91.49%` vs `38.89%`). Top-3 recall (`88.89%`) and the `<60%` confidence gate help mitigate risky guesses, not eliminate them.
- **Crop scope**: Only 17 classes covering tomato, potato, and maize. Other crops are out-of-distribution.
- **Class imbalance**: e.g. `Potato___healthy` has 152 PlantVillage images vs. 5,357 for `Tomato___Tomato_Yellow_Leaf_Curl_Virus`.
- **Advice review**: Newly added Tomato/Maize entries in `data/advice.json` are flagged `"needs_expert_review": true`. Advice is general guidance only, never gives pesticide doses, and always directs users to confirm with a local agriculture officer or Krishi Vigyan Kendra (KVK).

## Future Work

- **More crops & diseases**: Expand beyond tomato, potato, and maize to rice, wheat, cotton, chilli, and pulses with balanced real-field data.
- **Regional languages**: Add Marathi, Telugu, Tamil, Bengali, Punjabi, and Kannada advice and offline TTS (e.g. Piper / Indic-TTS).
- **On-device Android app**: Ship the 2.53 MB TFLite model inside a Flutter/Kotlin app with camera framing guidance and local SQLite feedback sync.
- **Better field robustness**: Field-background segmentation, temperature scaling for better confidence calibration, and active learning from KVK-verified farmer submissions.

## Project Layout

```
app.py                  Streamlit UI (camera/upload, bilingual toggle, voice, gate, feedback log)
Dockerfile              Optional container build
src/train.py            Two-phase MobileNetV2 transfer learning (+ optional field-photo mix)
src/evaluate.py         Validation plots (confusion matrix, per-class F1) & top-5 confusions
src/export_tflite.py    Dynamic-range TFLite quantization
src/verify_tflite.py    Keras vs TFLite agreement & size check
src/eval_field.py       Held-out real-field photo evaluation
src/infer.py            Offline TFLite inference wrapper (tflite_runtime -> TF Lite fallback)
src/advice.py           Bilingual advice lookup
src/generate_audio.py   Pre-generate cached Hindi/English MP3s
data/advice.json        Bilingual advice (17 trained classes + 3 extra + _default)
models/                 Shipped models/leaflens.tflite (2.53 MB), labels.json, metrics.json
docs/                   Plots, JSON summaries, and field_test_sources.md
tests/                  Pytest suite + 18 CC BY 4.0 field test photos
```

## License

MIT — see [LICENSE](LICENSE).
