<div align="center">

# TRUST: Deepfake Video Detection

**Flags deepfake videos with a CLIP vision transformer while training less than 0.05% of its weights.**

[![CI](https://img.shields.io/github/actions/workflow/status/kiran-kumars953/trust-deepfake-detector/ci.yml?branch=main&logo=githubactions&logoColor=white&label=CI)](https://github.com/kiran-kumars953/trust-deepfake-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/CLIP-ViT--B%2F16%20%7C%20L%2F14-FFD21E?logo=huggingface&logoColor=FFD21E)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet-5C3EE8?logo=opencv&logoColor=white)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebooks-20BEFF?logo=kaggle&logoColor=white)](notebooks/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

| **91.9%** | **0.968** | **0 / 123** | **~550×** |
|:---:|:---:|:---:|:---:|
| accuracy on all 123 held-out<br>DFDC test videos | ROC-AUC on the 107 test<br>videos v1 also scored | test videos where no<br>face was found (v1: 16) | fewer trained weights than<br>a CNN + LSTM baseline |

</div>

![TRUST v2 vs v1 vs CNN + LSTM baseline on the same held-out test videos](results/dfdc_sample/v2/proof_v2.png)

<sub>Measured once on a held-out test split after picking the model on validation only, on a Kaggle T4 GPU. Every number is rebuilt from the per-video files in [`results/`](results/dfdc_sample/v2/). Caveats are in [Results](#results).</sub>

## What it does

TRUST tells you whether a face video is **REAL** or a **deepfake**. It samples frames, finds the face, scores each crop with a CLIP vision transformer, and combines the frame scores into one verdict for the whole video.

Most deepfake detectors fine-tune a whole CNN and then fail on fakes made by methods they never saw. TRUST follows recent research that does the opposite: keep a large pre-trained encoder frozen and tune only its **LayerNorm** layers. That is **40,705 trainable weights (0.047%) with ViT-B/16, or 103,425 (0.034%) with ViT-L/14**. It also adds **self-blended fakes** during training, so the model learns blending artifacts in general rather than one generator's fingerprint.

## Tech stack

<table align="center">
  <tr>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original.svg" width="40" height="40" alt="Python" /><br><b>Python</b><br><sub>core language</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pytorch/pytorch-original.svg" width="40" height="40" alt="PyTorch" /><br><b>PyTorch</b><br><sub>training &amp; inference</sub></td>
    <td align="center" valign="top" width="96"><img src="https://huggingface.co/front/assets/huggingface_logo.svg" width="40" height="40" alt="Hugging Face" /><br><b>Hugging Face</b><br><sub>CLIP ViT encoder</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/opencv/opencv-original.svg" width="40" height="40" alt="OpenCV" /><br><b>OpenCV</b><br><sub>YuNet face detection</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/numpy/numpy-original.svg" width="40" height="40" alt="NumPy" /><br><b>NumPy</b><br><sub>metrics &amp; bootstrap CIs</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/streamlit/streamlit-original.svg" width="40" height="40" alt="Streamlit" /><br><b>Streamlit</b><br><sub>web demo</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/jupyter/jupyter-original.svg" width="40" height="40" alt="Jupyter" /><br><b>Jupyter</b><br><sub>training notebooks</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/kaggle/kaggle-original.svg" width="40" height="40" alt="Kaggle" /><br><b>Kaggle</b><br><sub>T4 GPU runs, DFDC data</sub></td>
    <td align="center" valign="top" width="96"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/githubactions/githubactions-original.svg" width="40" height="40" alt="GitHub Actions" /><br><b>GitHub Actions</b><br><sub>CI: tests + lint</sub></td>
  </tr>
</table>

## How it works

```mermaid
flowchart LR
    V[Video] --> S[Sample N frames<br/>evenly]
    S --> F[Detect face<br/>YuNet, square crop]
    F --> E[CLIP ViT-B/16 or L/14<br/>LayerNorm-tuned]
    E --> N[L2-normalise<br/>features]
    N --> H[Linear head<br/>P fake per frame]
    H --> A[Aggregate<br/>mean / median / top-25%]
    A --> D{score ≥ threshold?}
    D -->|yes| FAKE
    D -->|no| REAL
```

| Design choice | Why |
|---|---|
| **CLIP ViT encoder (B/16 or L/14)** | Pre-trained on 400M image-text pairs, so its features are general and not tied to one deepfake generator |
| **LayerNorm-only tuning** | Keeps the general features intact; reported to generalise across datasets better than full fine-tuning |
| **L2-normalised features + scaled linear head** | Puts features on a hypersphere, which stabilises training of a small head |
| **Self-Blended Images (SBI)** | Turns real faces into synthetic fakes (a colour/shape-altered copy of a face blended onto itself through a soft mask), so the model learns blend boundaries instead of memorising one generator |
| **Video-level scoring** | Per-frame noise averages out; `top25` aggregation catches fakes that only glitch in a few frames |
| **Threshold tuned on validation** | The checkpoint stores the Youden-optimal threshold; the test split is never used for tuning |
| **Face-crop cache** | Faces are extracted once to PNG, so later epochs run at GPU speed |

## Quick start

```bash
git clone https://github.com/kiran-kumars953/trust-deepfake-detector.git
cd trust-deepfake-detector
pip install -e ".[app,dev]"
pytest -q                       # 30 tests, no GPU or downloads needed
```

### 1. Build a manifest

Put videos in `real/` and `fake/` folders, or point at an unzipped Celeb-DF-v2 or DFDC folder directly. For DFDC, each fake is kept in the same split as its source video, so test faces are never seen in training:

```bash
python -m trust.manifest data/Celeb-DF-v2 \
    --test-list data/Celeb-DF-v2/List_of_testing_videos.txt --out manifest.csv
```

### 2. Train

```bash
python -m trust.train --manifest manifest.csv --cache cache/ --out runs/exp1 \
    --frames 16 --epochs 10 --batch 32 --sbi 0.3
```

No GPU? Two free options:

- [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb): Kaggle GPU with the DFDC sample videos built in, nothing to download. It ends with a proof cell (GPU, code commit, metrics, ROC curve, confusion matrix).
- [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb): Colab T4 with Celeb-DF-v2.

### 3. Evaluate on the held-out test split

```bash
python -m trust.evaluate --model runs/exp1/best.pt --manifest manifest.csv --split test --out results/
```

This writes `results/metrics.json` (accuracy, precision, recall, F1, ROC-AUC, EER, confusion matrix) and `results/predictions.csv` (one row per video).

### 4. Predict

```bash
python -m trust.predict --model runs/exp1/best.pt my_video.mp4
```

```json
[{"video": "my_video.mp4", "prediction": "FAKE", "fake_probability": 0.9132, "frames_used": 32}]
```

### 5. Web demo

```bash
streamlit run app/streamlit_app.py -- --model runs/exp1/best.pt
```

Upload a video and see the verdict, the fake probability and a per-frame score chart.

## Results

> **Latest:** TRUST v2 scores all 123 test videos at 91.9% accuracy (v1: 78.9%). See [TRUST v2](#trust-v2-more-training-faces-a-better-face-finder-a-larger-encoder) below.

Measured on 28 Nov 2026 on a Kaggle T4 GPU, using the 400-video sample of the [Deepfake Detection Challenge (DFDC)](https://www.kaggle.com/competitions/deepfake-detection-challenge). The test split is held out: every fake is kept in the same split as the real video it was made from, so the model never sees a test face during training. The decision threshold was picked on the validation split, never on test.

| Metric (123 held-out test videos) | Value |
|---|---|
| **ROC-AUC** | **0.959** |
| **Accuracy** | **90.7%** (97 / 107 videos with a detected face) |
| Precision / Recall (FAKE) | 91.7% / 96.3% |
| F1 | 0.939 |
| Balanced accuracy | 85.2% |
| Equal error rate | 11.1% |
| Videos with no detected face | 16 of 123 (reported as `NO_FACE`, not counted as correct) |

![TRUST proof: ROC, confusion matrix and training curve](results/dfdc_sample/proof.png)

**Source of truth** is in [`results/dfdc_sample/`](results/dfdc_sample/):
- `predictions.csv`: the verdict and score for every test video
- `metrics.json`: the numbers in the table
- `history.json`: validation AUC and accuracy for each epoch
- `make_figures.py`: rebuilds `proof.png` from those files
- `kaggle_console.png`: the run's own output on Kaggle

The run's code fingerprint is `608906f6839e`, the SHA-256 of `trust/*.py` and `pyproject.toml`.

**Read these numbers honestly:**
- **Small test set.** It has 107 scored videos, so one video is worth about one point of accuracy. Treat them as an early signal, not a benchmark.
- **Class imbalance.** About 75% of the test videos are fake, so balanced accuracy (85.2%) is the fairer single number. Most errors are real videos flagged as fake (7 of 27).
- **Missed faces.** The face detector missed every frame in 16 videos. If those count as errors, accuracy is 78.9%.
- **Next step.** Train on the full Celeb-DF-v2 or FaceForensics++ with [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb).

Reproduce it with [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb).

### Head-to-head: TRUST vs a classic CNN + LSTM detector

The baseline is the common CNN-RNN design (Güera & Delp, 2018): ResNeXt-50 with an LSTM over 20 face crops, with the whole network fine-tuned. Both models were evaluated with:
- the same split and the same 123 held-out test videos (checked in code)
- the same face crops
- each model's threshold tuned on validation

| Same 105 test videos (79 fake / 26 real) | TRUST | CNN + LSTM baseline |
|---|---|---|
| ROC-AUC | **0.958** | 0.942 |
| Accuracy | **90.5%** | 87.6% |
| Balanced accuracy | 84.6% | **86.6%** |
| F1 | **0.938** | 0.915 |
| Equal error rate | 0.114 | 0.115 |
| **Trainable weights** | **40,705** | 56,554,818 |

**Result: TRUST matches a fully fine-tuned CNN + LSTM while training about 1,400× fewer weights.**

![Head-to-head: ROC, metrics and trainable weights](results/dfdc_sample/baseline_cnn_lstm/comparison.png)

<details><summary>Kaggle run output (provenance)</summary>

![Kaggle console output of the head-to-head run](results/dfdc_sample/baseline_cnn_lstm/kaggle_console.png)

</details>

- **AUC difference:** +0.015 for TRUST, with a 95% paired-bootstrap interval of [−0.035, +0.067]. The interval includes zero, so this test set is too small to call a winner on accuracy.
- **Where each is stronger:** TRUST is ahead on AUC, accuracy and F1. The baseline is slightly better on real videos (balanced accuracy).
- **Source of truth:** [`results/dfdc_sample/baseline_cnn_lstm/`](results/dfdc_sample/baseline_cnn_lstm/) has the baseline's predictions, metrics, training history, `comparison.json` and `make_figures.py`, which rebuilds the chart.
- **Code:** [`benchmarks/`](benchmarks/) holds the baseline and the comparison script, and [`notebooks/benchmark_kaggle.ipynb`](notebooks/benchmark_kaggle.ipynb) reproduces the run.

### TRUST v2: more training faces, a better face finder, a larger encoder

v2 keeps the same DFDC split and is scored on the same 123 held-out test videos as v1 and the baseline. Three things changed:
- **YuNet face detector** (a small CNN from OpenCV Zoo) replaces the Haar cascade, with Haar kept as a fallback.
- **32 frames per training video** instead of 16, giving 7,193 training and 1,664 validation face crops (v1 had 2,846 and 559). These come from the same 400 videos, so this is more faces per video, not more videos.
- **Two encoders tried**, CLIP ViT-B/16 and ViT-L/14, both LayerNorm-tuned. The pick was made on **validation AUC only** (ViT-L/14: 0.9458 vs 0.9437), and only that model was run on the test set, once.

| Same held-out test split | TRUST v2 | TRUST v1 | CNN + LSTM baseline |
|---|---|---|---|
| **Accuracy, all 123 test videos** (no face found = wrong) | **91.9%** (113 / 123) | 78.9% | 76.4% |
| Test videos with no face found | **0** | 16 | 16 |
| ROC-AUC, the 107 videos v1 also scored | **0.968** | 0.959 | n/a |
| ROC-AUC, the 107 videos the baseline also scored | **0.969** | n/a | 0.943 |
| Balanced accuracy, vs v1 / vs baseline | **0.901 / 0.898** | 0.852 | 0.868 |
| Equal error rate, vs v1 / vs baseline | **0.074 / 0.077** | 0.111 | 0.115 |
| Trainable weights | 103,425 (0.034% of 303M) | 40,705 | 56,554,818 |

**Result: v2 gives a verdict on every test video and is right on 91.9% of all 123, up from 78.9% for v1.** Most of that gain comes from finding faces in the 16 videos the Haar cascade missed. On the videos both could score, v2 is also ahead on every metric, but the AUC gaps are small: +0.009 over v1, 95% paired-bootstrap interval [−0.029, +0.046], and +0.025 over the baseline, [−0.018, +0.067]. Both intervals include zero, so this test set cannot call v2 more accurate per video. It still trains about 550× fewer weights than the baseline.

![TRUST v2 vs v1 vs CNN + LSTM: accuracy over all test videos, ROC on shared videos, model selection on validation](results/dfdc_sample/v2/proof_v2.png)

<details><summary>Kaggle run output (provenance)</summary>

![Kaggle output of the v2 run: both candidates' training, the single test evaluation and the comparisons](results/dfdc_sample/v2/kaggle_console.png)

</details>

- **More honest notes:** AUC over all 123 test videos is 0.941, lower than 0.968 because it includes the 16 harder videos the older models skipped. The validation split is only 52 videos, so the gap between the two candidates (0.002) is within noise. Most remaining errors are still real videos flagged as fake (6 of 29).
- **Source of truth:** [`results/dfdc_sample/v2/`](results/dfdc_sample/v2/) holds the per-video `predictions.csv`, `metrics.json`, both candidates' training histories, `comparison_vs_v1.json`, `comparison_vs_baseline.json`, `coverage.json`, the test video list and `make_figures.py`. Rerun `python benchmarks/compare.py` and `python benchmarks/coverage.py` on those files to get the same numbers without a GPU.
- **Reproduce:** [`notebooks/improve_kaggle.ipynb`](notebooks/improve_kaggle.ipynb). The run's code fingerprint is `64b6dd659008`. Since then, one change: the learning-rate schedule now steps only when the mixed-precision scaler actually applies an optimizer update, which silences a PyTorch warning.

## Project layout

```
trust/
  faces.py       face detection and clamped square crops
  video.py       even frame sampling with seek + sequential fallback
  sbi.py         self-blended image synthesis
  model.py       CLIP encoder, LayerNorm-only tuning, L2-normalised head, checkpoints
  data.py        manifest reading, face cache, dataset + augmentation
  metrics.py     ROC-AUC, EER, report, threshold selection, frame aggregation
  train.py       training loop (AdamW, cosine schedule, AMP on GPU)
  evaluate.py    test-set evaluation -> metrics.json, predictions.csv
  predict.py     CLI inference -> JSON
  manifest.py    dataset folder -> path,label,split CSV
app/             Streamlit demo
notebooks/       Colab and Kaggle notebooks (training, baseline, v2)
tests/           unit + end-to-end tests (tiny random encoder, synthetic videos)
benchmarks/      CNN + LSTM baseline and head-to-head comparison
results/         verified results: predictions, metrics, history, proof figures
```

## Research this builds on

- Yermakov, Cech, Matas, Fritz. *Deepfake Detection that Generalizes Across Benchmarks.* WACV 2026. [arXiv:2508.06248](https://arxiv.org/abs/2508.06248) (LayerNorm tuning of CLIP with L2-normalised features)
- Shiohara, Yamasaki. *Detecting Deepfakes with Self-Blended Images.* CVPR 2022. [arXiv:2204.08376](https://arxiv.org/abs/2204.08376)
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Güera, Delp. *Deepfake Video Detection Using Recurrent Neural Networks.* AVSS 2018 (the CNN + LSTM baseline design)
- Wu, Peng, Yu. *YuNet: A Tiny Millisecond-level Face Detector.* Machine Intelligence Research, 2023. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT licence)
- Li et al. *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics.* CVPR 2020. [Dataset](https://github.com/yuezunli/celeb-deepfakeforensics)

The implementation in this repository is original. Pre-trained CLIP weights come from [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) and [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) on Hugging Face.

## Limitations

- Face finding uses the YuNet CNN detector (downloaded once and checked by SHA-256), falling back to OpenCV's Haar cascade if it is unavailable. Any video where no face is found is reported as `NO_FACE`, never silently counted.
- Audio is not used, so lip-sync-only fakes are out of scope.
- Like any detector, it should support a human decision, not replace one.

## License

MIT © 2026 Kiran Kumar S
