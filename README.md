# LeafLens 🌿

**When should a leaf scanner ask for a second opinion?** On one tomato photo the model scored potato late blight above 90%. The grower knows the crop. LeafLens uses that information to catch a mismatch before it reaches the grower.

LeafLens is a Hindi and English research prototype for tomato, potato and maize growers. Photograph one leaf, get a possible match or a reason to retake the photo, then take a bilingual field note to a local agriculture officer. The app runs on a laptop with a quantized 2.53 MB MobileNetV2. The model file size excludes Python, the runtime and cached speech.

Built for the Sustainability theme of [Neural Nexus, Elevate 3.0](https://api.unstop.com/hackathons/neural-nexus-aiml-hackathon-elevate-30-elevate-30-vijaybhoomi-university-1853619). See the two-page Round 1 draft in [Word](docs/LeafLens-Abstract.docx) or [PDF](docs/LeafLens-Abstract.pdf). Fill in team and college details before submission.

## Try it locally

Use Python 3.11 for the pinned training and app dependencies. On Windows, replace `python3.11` with `py -3.11` and activate with `.venv\Scripts\Activate.ps1`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/generate_audio.py
python -m streamlit run app.py
```

Generate speech once online. This sends only the static guidance text to gTTS. The 36 cached MP3 files in `audio/` are ignored by Git. Regenerate after changing guidance. If a clip is missing, voice generation requires an explicit click and internet access. Inference works offline with a local server. A hosted Streamlit deployment needs connectivity and processes photos on that server.

### 60-second demo

1. **0–15 seconds** — Select English → Examples → Tomato · B. Explain how checking the crop stops an otherwise high-scoring potato suggestion.
2. **15–30 seconds** — Select Tomato · A. Show the possible match, switch to हिन्दी, and play the cached audio. Explain that even a high score can be wrong.
3. **30–45 seconds** — Select Tomato · C. Show the uncertain result. Open the field-note panel, record how many plants show changes and download the bilingual HTML file. Open it offline.
4. **45–60 seconds** — Show the 86-photo comparison below. Explain how often LeafLens withheld a suggestion and how often a displayed suggestion was incorrect.

![LeafLens example with observation prompts and bilingual field note](docs/app_screenshot.png)

Examples come from [PlantDoc, Singh et al.](docs/field_test_sources.md) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example picker supplies the crop. The model runs on the actual pixels every time.

### Show how the model responds to the photo

Choose **English → Examples → Tomato · A**. Open **Which parts of the photo affected the score?** and click **Show score changes**. On our local run, blurring the outlined region lowered the yellow leaf curl score from 97.3% to 62.1%.

![Tomato example with the most influential area outlined in white](docs/score_changes.png)

LeafLens blurs one tile at a time in a 4 × 4 grid and runs the model 16 more times on demand. It always tracks the original class. Orange intensity represents a decrease in score, saturating at 30 percentage points. If every decrease is below one percentage point, the app skips the overlay. This experiment can flag possible background dependence. It cannot identify infected tissue, measure severity or verify the prediction. It leaves the screening decision unchanged.

Image adapted from [PlantDoc example 11](docs/field_test_sources.md), Singh et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LeafLens added the score overlay.

## What the app checks

- Select a supported crop. Other or unsure selections stop the scan. The upload path accepts JPG and PNG up to 12 MB and 24 megapixels, corrects phone orientation and checks for obvious exposure or detail problems.
- Score all 17 classes. The winning class must belong to the selected crop and score at least 60%. The app never forces a match by rescaling scores within a crop. The model score is uncalibrated.
- A withheld result gives a reason and retake guidance. A displayed result gives observation prompts. Always verify with a local agriculture officer or Krishi Vigyan Kendra (KVK) before acting.
- The optional HTML field note includes a smaller image without original metadata, crop, reported spread and screening outcome. The app does not automatically send it to anyone. Visible details in the photo can still identify people or places.
- Optional feedback on displayed, non-demo predictions records a timestamp, partial image hash, model label and score, language and response in `data/feedback_log.csv` on the server. Treat responses as user reports. Storage may be temporary on a hosting provider.

## How often does the app give a wrong suggestion?

Using the same shipped weights, preprocessing and runtime for all rules, we compared **86 additional PlantDoc test photos** against their dataset labels. Crop input came from the true crop for each image. This tests the case where the grower selects correctly.

| Rule | Correct shown | Wrong shown | Withheld | Coverage | Correct among shown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original score ≥60% | 32 | 19 | 35 | 51/86 | 62.7% |
| **App with capture and crop checks** | **32** | **13** | **41** | **45/86** | **71.1%** |
| Experiment with four views and crop check | 24 | 13 | 49 | 37/86 | 64.9% |

The app withheld six additional wrong suggestions. **It still showed 13 wrong suggestions and withheld 41 of 86 results.** The correct counts by crop were tomato 13/21 shown (55 photos), potato 7/8 (10 photos), maize 12/16 (21 photos). These are exploratory results on a dataset used to choose the rule. They cannot establish performance on new farms, diagnosis accuracy in practice or any reduction in spraying.

The four-view experiment required agreement between the original, a horizontal flip, a central 80% crop and its flip, with a mean score ≥60%. It looked promising on the [18 demo photos](docs/screening_demo.json) but lost eight correct answers on the [86 additional photos](docs/screening_additional.json) with no further reduction in wrong answers. The app uses the simpler rule.

### Reproduce the comparison

```bash
python -m pytest tests -q
python src/compare_screening.py
python src/fetch_field.py
python src/compare_screening.py --manifest data/plantdoc/additional/manifest.json --out docs/screening_additional.json
```

The fetch script uses a [pinned PlantDoc revision](https://github.com/pratikkayal/PlantDoc-Dataset/tree/5467f6012d78d1c446145d5f582da6096f852ae8), the 13 folder mappings from [the demo manifest](tests/field_photos/manifest.json), and Git blob IDs. Of 111 candidate test files, 86 remained after excluding exact matches with the PlantDoc training split, demo images and repeat test files. This does not rule out near-duplicates, label errors or overlap with PlantVillage. Images stay in the ignored `data/plantdoc/` directory. [Dataset attribution](docs/field_test_sources.md).

The comparison ran locally on Windows with Python 3.13.3, TensorFlow 2.21.0, NumPy 2.4.3 and Pillow 12.3.0. Streamlit 1.61.1 was used for browser tests. These differ from the original training pins. The local single-image run got **6/18** first choices right versus **7/18** in the archived report. Scores can shift across environments. Each new comparison records its model checksum and runtime versions.

## Original training and evaluation

The following archived results describe the model and original score-only rule. The plots predate the crop check.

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

The field-adapted model is shipped in `models/leaflens.tflite` because it lifts field top-3 recall by **+33.33 percentage points** (`10/18 -> 16/18`) and increases the fraction correct among displayed predictions on this small set (`5/16 -> 5/10` accepted accuracy) with only a 1.23 pp drop on PlantVillage validation.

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

### CLI and Docker

The CLI prints raw predictions without app safeguards. Docker attempts online speech generation during the build. Check the cache before an offline event.

```bash
python src/infer.py tests/field_photos/14_Potato___Late_blight.jpg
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

## What remains to validate

- The quality checks catch obvious capture failures. They cannot verify that a photo contains a leaf, identify every unsupported crop or detect all blur.
- Model classes are imbalanced. PlantVillage has 152 healthy potato images and 5,357 tomato yellow leaf curl images. Guidance still needs agricultural and language review.
- **Proposed 24-hour extension** — Collect a second photograph from another angle and preserve both for expert review. Measure coverage and wrong suggestions on the same independently labelled plants. Transformed copies of a single photo cannot establish whether a second capture helps.

## Project layout

```
app.py                     Streamlit workflow and optional feedback
src/triage.py              Photo checks and decision rule
src/explain.py             Optional blur sensitivity map
src/field_note.py          Upload handling and printable bilingual HTML
src/infer.py               Shared TFLite inference wrapper
src/advice.py              Bilingual advice lookup in data/advice.json
src/generate_audio.py      Cache voice by content and language
src/fetch_field.py         Additional PlantDoc test set preparation
src/compare_screening.py   Same-runtime comparison of three decision rules
src/train.py               MobileNetV2 transfer learning and field adaptation
src/evaluate.py            Validation metrics and plots
src/export_tflite.py       Dynamic-range quantization
src/verify_tflite.py       Keras and TFLite agreement
src/eval_field.py          Original score-only field evaluation
models/                    Shipped TFLite, labels and metrics
docs/                      Round 1 draft, benchmark reports and image attribution
tests/                     Pytest suite and 18 PlantDoc demo images
```

## License

Source code is MIT licensed. See [LICENSE](LICENSE) and [PlantDoc image credits](docs/field_test_sources.md).
