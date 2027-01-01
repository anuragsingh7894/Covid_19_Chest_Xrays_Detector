# COVID-XRay AI — Chest X-Ray Detection Dashboard

Dark neon Streamlit dashboard powered by all **5 trained models from `covid_19.ipynb`** exported into `notebook_models.joblib`.  
**Default active model:** `VGG16 + Augmentation`.

## Features

- **Dashboard**: Neon lungs hero header, drag-and-drop chest X-ray upload, live prediction result with confidence & 5-segment risk meter, model selector, 4 KPI cards (Accuracy, Precision, Recall, F1-Score), interactive ECharts Analytics (`Overview`, `Confusion Matrix`, `ROC Curve`, `Training History`), side Models panel with `+ Add Model`, Recent Predictions table, and Dataset Overview donut chart.
- **Predict (Upload)**: Single or batch X-ray uploads, held-out sample test scans, live **Grad-CAM** attention heatmap overlay, **all-model consensus** comparison, and standalone HTML report downloads.
- **Models**: Full registry for all 5 `covid_19.ipynb` models, classification reports, active-model switching, and upload support for compatible `.keras` / `.joblib` models.
- **Analytics**: Grouped multi-metric benchmark, expanded confusion matrix, multi-class OvR ROC curves, and training vs. validation accuracy/loss curves.
- **Dataset**: Real EDA explorer (`317` total images: `Covid: 137`, `Normal: 90`, `Viral Pneumonia: 90`), train/val/test split distribution, brightness and aspect-ratio charts, class weights, and sample gallery.
- **Experiments**: Notebook comparison summary table (with overfitting flag) and all **15 Keras Tuner RandomSearch trials** from `cnn_tuning/covid_xray`.
- **History**: Searchable, filterable prediction history log with CSV/JSON exports.
- **Reports**: Downloadable benchmark CSV/JSON and per-prediction standalone HTML reports.
- **Settings**: Configure default model, risk-level probability thresholds, Grad-CAM default, disclaimer visibility, profile display name, and `notebook_models.joblib` diagnostics.

## Models Exported from `covid_19.ipynb`

| Model | Role | Preprocessing | Input Size | Test Accuracy | Weighted F1 | Macro AUC | Total Params | Trainable Params |
|---|---|---|---|---:|---:|---:|---:|---:|
| **VGG16 + Augmentation** | **Default** | `vgg16` | 128 × 128 | 84.85% | 0.8516 | 0.9623 | 14,780,739 | 66,051 |
| VGG16 | Fine-tuned transfer learning | `vgg16` | 128 × 128 | 80.30% | 0.8050 | 0.9754 | 14,780,739 | 7,145,475 |
| Basic CNN | Baseline CNN | `rescale` | 128 × 128 | 87.88% | 0.8785 | 0.9743 | 7,392,707 | 7,392,707 |
| Weighted CNN | Class-weighted CNN | `rescale` | 128 × 128 | 92.42% | 0.9251 | 0.9812 | 7,392,707 | 7,392,707 |
| Keras-Tuned CNN | Best RandomSearch (`trial_03`) | `rescale` | 128 × 128 | 56.06% | 0.5304 | 0.7784 | 56,643 | 56,387 |

## Run Locally

```bash
./covid_env/bin/streamlit run app.py
```

To re-export `notebook_models.joblib` from scratch using the exact `covid_19.ipynb` architectures:

```bash
./covid_env/bin/python export_notebook_models.py
```

## Deploying to Streamlit Community Cloud

> **Important GitHub file-size note:** `notebook_models.joblib` is **157.96 MB** (after stripping unused optimizer state), which exceeds GitHub's standard 100 MB per-file push limit.

Use **Git LFS** before pushing to GitHub:

```bash
git lfs install
git lfs track "notebook_models.joblib"
git add .gitattributes notebook_models.joblib app.py model_utils.py ui_styles.py charts.py requirements.txt .streamlit/ assets/ README.md
git commit -m "Add COVID-XRay AI Streamlit dashboard and trained models"
git push
```

Then connect the repository on [Streamlit Community Cloud](https://share.streamlit.io/) with main file path `app.py`. The app does **not** require uploading the raw `data/Covid19-dataset` folder — all EDA statistics, evaluation reports, Keras Tuner trials, and 6 held-out sample X-ray thumbnails are embedded inside `notebook_models.joblib`.

## Disclaimer

This application is an **academic research demonstration** trained on a 317-image Kaggle chest X-ray dataset (`covid_19.ipynb`). It is **not** a medical device and must not be used for clinical diagnosis without qualified radiological review.
