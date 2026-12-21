# LeafLens 🌿

**One agriculture officer has time for five reviews. Which AI suggestions should they check?**

LeafLens helps a field worker choose which AI suggestions to double-check with an agriculture officer. A second classifier scores the first model's suggestion. The worker can prioritize the weakest support or give every crop a turn. The officer can open a single offline file and return an independent assessment without seeing either AI answer.

The Hindi and English prototype can suggest names for 32 kinds of produce and 13 leaf types. Disease screening covers tomato, potato and maize leaves. The 2.53 MB MobileNetV2 file size excludes identification, the runtime and cached speech.

Built for the Sustainability theme of [Neural Nexus, Elevate 3.0](https://api.unstop.com/hackathons/neural-nexus-aiml-hackathon-elevate-30-elevate-30-vijaybhoomi-university-1853619). See the new two-page review proposal in [Word](docs/LeafLens-Review-Abstract.docx) or [PDF](docs/LeafLens-Review-Abstract.pdf). Fill in team and college details before submission. The [original single-scan proposal](docs/LeafLens-Abstract.pdf) is also available.

![The second model selects five cases for review](docs/field_check.png)

## Try it locally

Use Python 3.11 for the pinned training and app dependencies. On Windows, replace `python3.11` with `py -3.11` and activate with `.venv\Scripts\Activate.ps1`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-field.txt
python src/field_model.py
python src/generate_audio.py
python -m streamlit run app.py
```

Generate speech once online. This sends only the static guidance text to gTTS. The 36 cached MP3 files in `audio/` are ignored by Git. Regenerate after changing guidance. If a clip is missing, voice generation requires an explicit click and internet access. Inference works offline with a local server. A hosted Streamlit deployment needs connectivity and processes photos on that server.

### Identify a vegetable, fruit or leaf

Choose **English → Upload or Camera → Other / unsure · Identify**. Centre one item in daylight. Try a carrot, cucumber, bell pepper or tomato. A recognized tomato, potato or maize leaf requires confirmation before disease screening. For uncertain results and other crops you can download a bilingual photo note for an officer.

The [identifier](models/identification.npz) uses a separate logistic regression model on frozen DINOv2 features. It learned from 674 images sampled from [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) and [Food and Vegetables](https://huggingface.co/datasets/jeffbrian/Food_and_Vegetables). We reserved non-training images first and filtered likely duplicates using perceptual hashes, including mirrored copies. Check dataset rights before redistributing photos.

| [Small evaluation](docs/identification.json) | Photos | Correct first choice | Shown at score ≥ 0.50 | Correct among shown |
|---|---:|---:|---:|---:|
| Produce | 146 | 135 | 129 | 125 |
| Leaves | 65 | 54 | 54 | 49 |

These counts measure identification on known classes before app photo-quality checks. They do not establish field performance, disease accuracy or reliable detection of unfamiliar objects. The model can confidently mislabel an unsupported item. To reproduce, run `python src/fetch_identification.py` online, then `python src/train_identification.py` after the encoder setup above.

### Optional live second model

Identification and live second checks share the encoder installed above. If you skipped the following two steps, the original leaf scanner, photo notes and [stored review scores](data/review/field_support.json) still work.

```bash
python -m pip install -r requirements-field.txt
python src/field_model.py
```

Restart Streamlit after setup. Docker builds include crop identification, the live field check and CPU agents by default. See [EC2 Docker build and verification](docs/EC2.md) for the smaller image. The field model uses a [24.4 MB quantized ONNX encoder](https://huggingface.co/onnx-community/dinov2-small-ONNX/blob/main/onnx/model_quantized.onnx) based on [Meta's DINOv2 Small](https://huggingface.co/facebook/dinov2-small) and a local [classification head](models/field_head.npz). The download script checks the encoder's SHA-256. Photos stay on the Streamlit server during inference.

Try **English → Examples → Tomato · D**. In the local run, MobileNet scored early blight at 89.9%. The second model gave the same suggestion 0.7%. The screen shows the original hypothesis and a warning. The text and audio switch to retake and referral guidance, and the note asks for an independent assessment. Neither score is a calibrated probability that a disease is present.

The second model covers 13 classes. It cannot assess healthy maize or potato, tomato target spot or tomato spider mites. The original 17-class scanner still handles those categories. If a case in the desk has no second-model score, the desk uses entropy for that batch. Both models learned from PlantDoc, so they can make the same mistake.

### When a leaf scan is uncertain

If the mobile score falls below 60% for the selected crop or the live models disagree, LeafLens asks MobileNet and DINOv2 to compare the original photo and two square regions. A crop mismatch on the original stops this check. Regions with a crop mismatch are excluded. The app lists up to three disease labels by how often each model put them first. The views share pixels and cannot independently confirm a diagnosis.

On the additional PlantDoc development set, 30 photos had a weak initial score. The app displayed leads for 29 and the reference label appeared somewhere in the list for 19 of the 30. This measures shortlist coverage, not diagnostic accuracy. No case met the consistency check across both models and all three views.

When relevant, the app asks about signs described by University of Minnesota Extension for [leaf mold](https://extension.umn.edu/disease-management/tomato-leaf-mold), [bacterial spot](https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper) and [early blight](https://extension.umn.edu/disease-management/early-blight-tomato-and-potato). The downloaded note records the grower's observation and withholds the uncertain labels. This workflow uses local models and fixed decision rules. No API key is needed.

### Optional AI agents on EC2

Use the [Docker guide](docs/EC2.md) to build and verify the CPU image. Choose **English → Examples → Tomato · D → Run AI agents**. A vision agent chooses a region to inspect. A research agent selects local symptom references. A comparison agent picks a check from the models' shortlist or abstains. A verification agent can veto that check and suggest another photo. All four roles use one Qwen3-VL model. A choice prioritizes what to inspect and does not count as independent confirmation.

With the development photos and CPU bundle available, `python src/eval_agents.py --one-per-crop` runs a small smoke test on the first weak case per available crop. The full `python src/eval_agents.py` compares the agent's priority with the original first lead on the same cases and counts abstentions. The agent has not demonstrated an accuracy gain.

### 60-second review demo

1. Open **English → Review desk → PlantDoc replay**. Leave five slots available. All five go to tomato when LeafLens ranks by uncertainty alone.
2. Enable **Check with a second model**. The queue selects five disagreements with PlantDoc, up from two. They are all tomato. Enable **Give each crop a turn first** to include potato and maize as well. This selects three disagreements in five reviews. At 20 slots, both second-model queues select ten.
3. Return to five slots. Open **Send for independent review offline** and download the form. Open it in a browser without internet, pick a response such as “Request a new photo” and save the JSON reply. [A prebuilt five-case form](docs/LeafLens-Review-Demo.html) uses the original entropy ranking with crop coverage.
4. Import the reply in the same desk. Show the side-by-side result or a follow-up request. A disagreement needs investigation. The reviewer's identity is unverified and answers never update the model.

### Use your own scans

After a possible match on a camera or uploaded photo, choose **Add to the review desk → Add this scan**. Repeat for additional cases. Open **Review desk → My scans**. Only selected scans enter the queue. Withheld results follow the existing retake and referral workflow. The desk audits AI suggestions and does not decide who qualifies for agricultural advice.

Up to 45 scans and their answers stay in the current Streamlit session. Keep it open until you import the replies. A refresh or restart can lose the queue. The desk re-encodes each photo at up to 800 pixels on its longest side, removes metadata and deduplicates identical previews of the same crop. Visible information can still identify people or farms. Ask permission before sharing. Clearing the desk does not remove downloaded files.

The offline form sorts by case ID, contains the crop-specific list of choices, and omits rankings, scores, original filenames and AI or dataset answers. Its JavaScript saves choices and case IDs to a local file. The app checks the workspace, IDs and allowable choices on import. It rejects a conflicting batch until the previous assessments are cleared. The separate single-scan field note shows the AI result unless it was withheld or the models disagree.

### What the review experiment measures

Of the 86 photos below, the app showed 45 suggestions. The full benchmark retains all 45. We manually excluded one teaching slide containing a diagnosis and five stock-watermarked images from the hands-on exercise. That leaves 39 cases with 11 differences between model and dataset labels. See the [stored outputs, image sources and exclusions](data/review/manifest.json). We examined this set while developing the ranking. This replay measures which disagreements get selected, without assuming that an officer would correct them.

| Pool and slots | Lowest top score | Highest entropy | Least second-model support | One per crop, then least support | Random expectation |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 45, review 5 | 2 | 3 | 5 | 3 | 1.44 |
| Exercise 39, review 5 | 2 | 2 | 5 | 3 | 1.41 |
| Exercise 39, review 10 | 3 | 4 | 8 | 7 | 2.82 |
| Exercise 39, review 20 | 6 | 6 | 10 | 10 | 5.64 |

Shannon entropy uses all 17 scores, summing `-p × log₂(p)` for positive scores. A dispersed distribution gets priority. More possible classes for one crop can influence this ranking. The second ranking instead puts the lowest DINOv2 score for MobileNet's chosen class first. The crop option takes one case per crop in priority order while slots last, then fills the rest by the selected rule. Random expectation equals slots × mismatches ÷ pool size. The reference disease only enters after ranking. The experiment assumes correct grower crop identification.

The replay runs without downloading data. To regenerate it from the original images, run `python src/fetch_field.py` and then `python src/build_review.py`. The [PlantDoc](docs/field_test_sources.md) previews by Singh et al. are resized and re-encoded under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Why use the second model for review?

On 86 photos, requiring agreement reduced mismatches but lost correct suggestions. The app retains the original possible match for auditing and flags conflicts. The [model comparison](docs/field_comparison.json) includes both sets, predictions, checksums and every review budget.

| Experiment | Correct | Wrong | Withheld |
| --- | ---: | ---: | ---: |
| MobileNet crop check | 32 | 13 | 41 |
| DINOv2 classifier alone | 30 | 5 | 51 |
| Mean scores | 29 | 7 | 50 |
| Same top class and mean score ≥60% | 29 | 4 | 53 |

All 86 references fall inside the smaller classifier's 13 classes. The separate 18-photo demo had six correct suggestions and four wrong with DINOv2 alone versus six correct and three wrong with MobileNet. The tests are exploratory. Choosing review cases on this dataset cannot establish how many actual errors an officer would correct on a new farm.

To reproduce, complete the optional live setup and prepare the replay first. Then run the following commands from the project root.

```bash
python src/fetch_training.py
python src/train_field.py
python src/compare_models.py
```

Training uses approximately 395 MB of PlantDoc training photos, kept outside Git. The fetch step checked file hashes and excluded exact test overlap, duplicate content and conflicting labels. The training script compares perceptual hashes in both orientations. At a Hamming distance of six or less, it removed 44 near matches within training and five near test matches, leaving 1,170 photos. This heuristic can miss copies or remove unrelated photos. We fit logistic regression on normalized class-token and mean patch features from a frozen encoder. Five training folds determined regularization by log loss. See [training results](docs/field_training.json). The recorded run used ONNX Runtime 1.31.0 and scikit-learn 1.9.0 on CPU.

### Alternative single-scan demo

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
src/review.py              Ranking and replay comparison
src/review_ui.py           Session queue and returned assessments
src/review_packet.py       Offline form export and reply validation
src/review_form.html       Bilingual standalone review form
src/build_review.py        Rebuild the PlantDoc replay and demo form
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
