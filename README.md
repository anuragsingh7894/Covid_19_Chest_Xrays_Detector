# COVID-XRay AI — Chest X-Ray Classification & Analytics

<p align="center">
  <img src="logo_lungs.png" alt="COVID-XRay AI lungs logo" width="110" />
</p>

<h3 align="center">An end-to-end deep learning project for classifying chest X-ray images</h3>

<p align="center">
  <b>TensorFlow · Keras · CNN · Transfer Learning · Streamlit · Grad-CAM · EDA</b>
</p>

<p align="center">
  <a href="https://github.com/anuragsingh7894/Covid_19_Chest_Xrays_Detector">Repository</a>
  ·
  <a href="https://share.streamlit.io/">Streamlit Community Cloud</a>
</p>

---

## Project overview

COVID-XRay AI is an academic machine-learning project that explores whether deep-learning models can distinguish three chest X-ray categories: **COVID**, **Normal**, and **Viral Pneumonia**.

The work covers the complete workflow: loading and exploring an image dataset, preprocessing and splitting the data, building multiple CNN approaches, evaluating their predictions, comparing models, exporting the trained models, and presenting the results through a multi-page Streamlit dashboard.

> **Important:** This is an educational research demonstration, not a medical device. It must not be used to diagnose, rule out, or manage a medical condition. Any real clinical assessment requires qualified healthcare professionals and appropriate testing.

## Application screenshots

> Replace the placeholders below with screenshots of the running Streamlit application. Keep the image files in the `screenshots/` folder and use the same filenames, or update the paths to match your files.

### 1. Main dashboard

<!-- Add screenshot here: `screenshots/01-dashboard.png` -->\n\n> **Screenshot pending:** Add `screenshots/01-dashboard.png` to display the main dashboard view.\n\n*Overview of the application, including X-ray upload, prediction summary, selected model, key evaluation metrics, and dashboard visualizations.*

### 2. X-ray prediction and Grad-CAM

<!-- Add screenshot here: `screenshots/02-prediction-gradcam.png` -->\n\n> **Screenshot pending:** Add `screenshots/02-prediction-gradcam.png` to display the x-ray prediction and grad-cam view.\n\n*Upload an X-ray, run inference, review class probabilities, and inspect the Grad-CAM attention overlay when supported by the selected model.*

### 3. Model registry

<!-- Add screenshot here: `screenshots/03-models.png` -->\n\n> **Screenshot pending:** Add `screenshots/03-models.png` to display the model registry view.\n\n*Browse the five notebook-trained models, inspect evaluation information, switch the active model, and add a compatible custom model.*

### 4. Analytics

<!-- Add screenshot here: `screenshots/04-analytics.png` -->\n\n> **Screenshot pending:** Add `screenshots/04-analytics.png` to display the analytics view.\n\n*Compare model metrics and inspect confusion matrices, ROC curves, and training/validation history.*

### 5. Dataset explorer

<!-- Add screenshot here: `screenshots/05-dataset.png` -->\n\n> **Screenshot pending:** Add `screenshots/05-dataset.png` to display the dataset explorer view.\n\n*Explore class distribution, dataset splits, image properties, and example X-ray images.*

### 6. Experiments and hyperparameter tuning

<!-- Add screenshot here: `screenshots/06-experiments.png` -->\n\n> **Screenshot pending:** Add `screenshots/06-experiments.png` to display the experiments and hyperparameter tuning view.\n\n*Review the model comparison and Keras Tuner RandomSearch experiments.*

### 7. Prediction history and reports

<!-- Add screenshot here: `screenshots/07-history-reports.png` -->\n\n> **Screenshot pending:** Add `screenshots/07-history-reports.png` to display the prediction history and reports view.\n\n*Search prediction history and export history or evaluation reports.*

### 8. Settings

<!-- Add screenshot here: `screenshots/08-settings.png` -->\n\n> **Screenshot pending:** Add `screenshots/08-settings.png` to display the settings view.\n\n*Configure the default model, probability thresholds, Grad-CAM preference, disclaimer visibility, profile display name, and model-bundle diagnostics.*

---

## Problem statement

Chest X-ray images contain visual patterns that can be difficult to assess consistently without specialist interpretation. The project investigates a computer-vision workflow that classifies X-ray images into the dataset's three labels and makes model behaviour and evaluation results easier to inspect.

The project goals were to:

- Prepare labelled chest X-ray images for deep-learning experiments.
- Build and compare a baseline CNN, transfer-learning models, a class-weighted CNN, and a tuned CNN.
- Evaluate performance using more than accuracy, including precision, recall, F1-score, confusion matrices, and ROC-AUC.
- Make the trained models accessible through an interactive interface.
- Provide model comparison, dataset exploration, prediction history, and downloadable reports in one place.

## Dataset

The notebook uses the **COVID-19 Image Dataset** from Kaggle:

- Dataset: [pranavraikokte/covid19-image-dataset](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset)
- Classes: `Covid`, `Normal`, and `Viral Pneumonia`
- Image input size used in the notebook: **128 × 128 × 3**

The dashboard's embedded dataset summary reports **317 images** in total:

| Class | Images |
|---|---:|
| COVID | 137 |
| Normal | 90 |
| Viral Pneumonia | 90 |
| **Total** | **317** |

The notebook obtains the dataset through the Kaggle API and reads images from the dataset's folder structure. It explores sample images and class counts, then prepares training, validation, and test data.

## What I built

### 1. Data loading and preprocessing

- Downloaded the Kaggle dataset using the Kaggle API.
- Loaded images and their folder-based labels.
- Resized images to a consistent **128 × 128** input size.
- Normalized pixel values for CNN training.
- Created training, validation, and test datasets.
- Visualized example images and class counts.

### 2. Model development

I trained five model variants and exported them together so the application can compare them without retraining at startup.

| Model | Approach | Test accuracy | Weighted F1 | Macro ROC-AUC |
|---|---|---:|---:|---:|
| Basic CNN | Convolutional neural network baseline | 90.91% | 0.9083 | 0.9793 |
| VGG16 | Transfer learning / fine-tuning | **92.42%** | **0.9242** | **0.9844** |
| VGG16 + Augmentation | VGG16 with data augmentation | 84.85% | 0.8509 | 0.9544 |
| Weighted CNN | CNN trained with class weights | 89.39% | 0.8939 | 0.9833 |
| Keras-Tuned CNN | Best configuration from the RandomSearch run | 30.30% | 0.1409 | Not recorded in the notebook output |

**Best model in the notebook comparison: VGG16**, with 92.42% test accuracy and 0.9242 weighted F1 on the 66-image held-out test set. The Streamlit app's configured default is nevertheless **VGG16 + Augmentation**, so the dashboard default and the notebook's highest-scoring model are not the same.

**Notebook consistency note:** The direct Basic CNN classification report in cell 38 records 90.91% test accuracy. The later comparison table in cell 44 displays 84.85% for that row because it uses the `test_accuracy` variable rather than the Basic CNN's separately evaluated accuracy. The README reports the direct classification-report result and documents this mismatch rather than silently treating the two values as equivalent.

These values describe this notebook run and its small held-out split only. They are not evidence of clinical performance and should not be interpreted as expected accuracy on new data.

### 3. Training controls and tuning

The notebook includes training practices such as:

- Early stopping with best-weight restoration.
- Data augmentation for the VGG16 augmentation experiment.
- Class weights computed from the training-label distribution.
- Keras Tuner `RandomSearch` with up to **15 trials**.
- Search over CNN depth, filter counts, dense units, dropout, augmentation, optimizer, and learning rate.
- Learning-rate reduction on validation-loss plateaus for the tuning search.

### 4. Model evaluation

The evaluation/export workflow records:

- Test accuracy.
- Weighted precision, recall, and F1-score.
- Macro one-vs-rest ROC-AUC.
- Confusion matrix and per-class classification report.
- ROC curve data for each class.
- Training and validation accuracy/loss history.
- Test-set image count.

### 5. Model export and inference

The notebook exports the five already-trained Keras models into a single `notebook_models.joblib` bundle. The bundle includes model bytes and evaluation metadata, so the Streamlit application can load the saved models and associated reports instead of training them each time it starts.

The app's model utilities handle bundle loading, model resolution, image preprocessing, prediction, probability calculation, Grad-CAM overlays, model comparison, and report/history serialization.

### 6. Streamlit application

The Streamlit application is organized into nine navigation sections:

| Section | What it provides |
|---|---|
| Dashboard | X-ray upload, prediction summary, model selection, KPI cards, recent predictions, and dataset overview |
| Predict (Upload) | Single/batch image prediction, held-out sample tests, Grad-CAM, model consensus, and HTML report downloads |
| Models | Five-model registry, model metrics, active-model switching, and compatible custom model upload |
| Analytics | Model metric comparison, confusion matrices, ROC curves, and training-history charts |
| Dataset | Class counts, split distribution, image-property charts, class weights, and sample gallery |
| Experiments | Model comparison and Keras Tuner trial results |
| History | Searchable prediction log with CSV/JSON exports |
| Reports | Downloadable evaluation benchmarks and individual prediction HTML reports |
| Settings | Default model and inference/display preferences |

The interface uses separate modules for the application, model utilities, chart configurations, and visual styling: `app.py`, `model_utils.py`, `charts.py`, and `ui_styles.py`.

## Challenges faced and how I addressed them

The table below distinguishes implementation decisions visible in the notebook/repository from deployment considerations. It does not claim undocumented debugging incidents.

| Challenge | How the project addresses it |
|---|---|
| Different image dimensions and pixel ranges | Images are resized to a common 128 × 128 input shape and pixel values are normalized for model training. |
| Limited dataset size and class imbalance | I explored class counts, applied augmentation in one experiment, and trained a class-weighted CNN using weights computed from training labels. |
| Choosing an appropriate architecture | I compared a basic CNN with VGG16 transfer learning, an augmented VGG16 variant, a weighted CNN, and a Keras-Tuned CNN. |
| Avoiding reliance on accuracy alone | I recorded weighted precision/recall/F1, macro ROC-AUC, confusion matrices, per-class reports, and ROC curves. |
| Hyperparameter selection | I used Keras Tuner RandomSearch and training callbacks to explore model configurations and control training. |
| Serving several trained models in one application | I exported the five trained models and their evaluation metadata into a versioned Joblib bundle, then added model-loading and model-selection utilities. |
| Making model output understandable | The app shows class probabilities, a risk-style visual indicator, model information, analytics, and Grad-CAM overlays where supported. |
| Keeping the interface maintainable | I separated UI styling, charts, model/inference utilities, and page orchestration into individual Python modules. |
| Large model artifact and GitHub hosting | The bundled model file is approximately 158 MB according to the repository's deployment note, above GitHub's normal 100 MB single-file push limit. Use Git LFS or external artifact hosting and download the bundle at app startup; see the deployment section below. |

### Notes on model performance

The Keras-Tuned CNN did not perform as well as the other tested architectures in this run. This is an important experimental result: hyperparameter tuning does not guarantee an improvement, especially with a small dataset and a limited search budget.

VGG16 was the strongest model in the notebook's final comparison, with 92.42% test accuracy, 0.9242 weighted F1, and 0.9844 macro ROC-AUC. The Weighted CNN reached 0.9833 macro ROC-AUC but did not exceed VGG16's recorded accuracy or weighted F1. These metrics describe performance only on the notebook's held-out test split. They should not be generalized to other hospitals, scanners, patient populations, or clinical settings.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | TensorFlow, Keras |
| Computer vision / image handling | OpenCV (notebook), Pillow |
| Data processing | NumPy, Pandas |
| Visualization | Matplotlib, Streamlit charts / ECharts-based options |
| Model tuning | Keras Tuner |
| Evaluation | scikit-learn |
| Model packaging | Joblib |
| Web application | Streamlit |

## Repository structure

```text
Covid_19_Chest_Xrays_Detector/
├── app.py                       # Streamlit app and page navigation
├── charts.py                    # Analytics chart configurations
├── covid_19.ipynb               # Data preparation, training and evaluation notebook
├── export_notebook_models.py    # Export notebook-trained model bundle
├── model_utils.py               # Model loading, prediction, Grad-CAM and reports
├── ui_styles.py                 # Dashboard styling and reusable UI components
├── requirements.txt             # Python dependencies
├── notebook_models.joblib       # Exported model bundle (large artifact; host separately)
├── hero_banner.jpg               # Dashboard visual asset
├── logo_lungs.png                # Application logo
├── neural_net_icon.png           # UI icon
└── screenshots/                  # Add screenshots of the Streamlit app here
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/anuragsingh7894/Covid_19_Chest_Xrays_Detector.git
cd Covid_19_Chest_Xrays_Detector
```

### 2. Create and activate a virtual environment

**Linux / WSL**

```bash
python3 -m venv covid_19
source covid_19/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv covid_19
.\covid_19\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the model bundle

The app expects `notebook_models.joblib` in the project directory by default, as configured by `BUNDLE_PATH` in `model_utils.py`. This generated model artifact is intentionally excluded from Git by `.gitignore`.

There are two ways to create it:

**Option A — export the models from your notebook session**

Run the notebook through its final model-export cell (cell 47). This path packages the model objects already trained in that notebook session. It requires the notebook variables and trained model objects to exist in the active runtime.

**Option B — use the standalone exporter**

Prepare the Kaggle dataset at `data/Covid19-dataset/` with the expected `train/` and `test/` class folders. Also make sure the saved Keras Tuner trial files exist under `cnn_tuning/covid_xray/trial_*/trial.json`. Then run:

```bash
python export_notebook_models.py
```

**Important difference:** `export_notebook_models.py` rebuilds and trains the five model variants itself, then packages their weights and evaluation metadata. It does not load the already-trained model objects from an open notebook session. Because it trains again, its scores and resulting model bundle can differ from the notebook's recorded run.

If the model bundle is hosted outside the repository, download it into the project directory before starting Streamlit. Do not commit the generated bundle as a regular Git file.

### 5. Start the dashboard

```bash
streamlit run app.py
```

## Deploying on Streamlit Community Cloud

The application code and model artifact have different hosting needs. The repository's model bundle is approximately 158 MB, which is larger than GitHub's normal 100 MB single-file push limit. Do not try to upload it as an ordinary Git file.

Recommended options:

1. **Git LFS:** Track `notebook_models.joblib` with Git LFS. Check the current GitHub LFS storage and bandwidth allowance for your account/plan before choosing this route.
2. **External model storage:** Store the bundle in a file/object storage service and configure the Streamlit app to download it at startup using a secret URL or authenticated access token. Keep credentials in Streamlit secrets, never in source code.
3. **Release assets:** GitHub Releases can be useful for downloadable build artifacts, but do not assume a release asset bypasses GitHub's repository file-size and release asset limits. Confirm the current limit and ensure the app can download the asset at runtime.

For Streamlit Community Cloud, connect this repository and set `app.py` as the main file. Configure any external model-download credentials in the app's Secrets settings. The raw dataset is not required at runtime for the embedded summaries and held-out sample data included in the bundle.

## Future improvements

- Evaluate on a larger, independent, and clinically curated dataset.
- Add patient-level and external validation where appropriate.
- Improve reproducibility with fixed split definitions, random seeds, and recorded experiment configurations.
- Add calibration and class-specific sensitivity/specificity analysis.
- Profile CPU/RAM usage and reduce cold-start time for hosted inference.
- Add automated tests for image preprocessing, bundle validation, and prediction outputs.
- Clearly version model artifacts and document the source and evaluation split for every released model.

## Learning outcomes

Through this project, I practised an end-to-end computer-vision workflow: preparing image data, training CNN and transfer-learning models, addressing class imbalance, running hyperparameter search, evaluating multiclass predictions, packaging trained models, and building a Streamlit interface around model inference and analytics.

## Acknowledgements

- Dataset: [COVID-19 Image Dataset on Kaggle](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset)
- Deep-learning framework: [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/)
- Application framework: [Streamlit](https://streamlit.io/)

---

<p align="center">
  Built as an educational deep-learning and Streamlit project by <a href="https://github.com/anuragsingh7894">Anurag Singh</a>.
</p>
