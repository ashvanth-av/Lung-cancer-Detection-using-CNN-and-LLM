# 🫁 LungAI Detect v2 — Clinical Decision Support

> Explainable deep learning system for lung cancer detection from CT scans.
> EfficientNet-B4 + SE-Attention + TTA · SHAP+GradCAM++ · Lung-RADS/Fleischner · Claude LLM Doctor Chat.

---

## 🆕 What's New in v2

| Component | v1 | v2 |
|-----------|----|----|
| **Backbone** | EfficientNet-B3 | **EfficientNet-B4 + SE-Attention** |
| **Inference** | Single-pass | **5-view TTA + temperature calibration** |
| **Preprocessing** | Single HU window | **3-window CLAHE fusion (lung/mediastinum/nodule)** |
| **Segmentation** | Fixed threshold | **Otsu adaptive + convex-hull refinement** |
| **Nodule detection** | None | **Blob analysis: HU range + circularity/solidity filters** |
| **ROI crop** | Lung bbox | **Nodule-centered crop with context padding** |
| **SHAP** | GradientExplainer only | **SHAP + GradCAM++ fused; bi-cubic + Gaussian smoothed** |
| **Heatmap** | Basic hot colormap | **Clinical colormap + annotated overlay (boxes + nodule circles)** |
| **SHAP regions** | Raw pixel coords | **Anatomical zone labels (RUL/RLL/LUL/LLL/Hilar/Apical)** |
| **Report** | Generic summary | **Structured radiology report: Lung-RADS 2022 + Fleischner 2017 + TNM** |
| **LLM Chat** | Basic Q&A | **Doctor consultant mode: differential Dx, biopsy criteria, staging, PET-CT** |
| **Patient form** | Age + smoking | **Age + Sex + Smoking + Prior imaging + Symptoms** |
| **UI** | 3 result panels | **4 panels + Nodule Candidates sidebar + Lung-RADS badge** |

---

## 🏗 Project Structure

```
lung_cancer_detection/
├── backend/
│   ├── app.py                          # Flask entry point
│   ├── config.py                       # Configuration
│   ├── requirements.txt
│   ├── train.py                        # Training script
│   ├── models/
│   │   └── efficientnet_model.py       # EfficientNet-B4 + SE-Attention + TTA
│   ├── preprocessing/
│   │   └── ct_preprocessor.py         # 3-window CLAHE + Otsu + nodule detection
│   ├── explainability/
│   │   └── shap_explainer.py          # SHAP + GradCAM++ + anatomy labeling
│   ├── clinical/
│   │   └── llm_report_generator.py    # Lung-RADS/Fleischner report + doctor chat
│   ├── routes/
│   │   └── api_routes.py              # REST endpoints
│   └── utils/
│       └── prepare_lidc_dataset.py    # LIDC-IDRI preparation
├── frontend/
│   └── src/
│       ├── pages/Dashboard.js         # Main clinical dashboard
│       └── components/
│           ├── PredictionResult.js    # Prediction + nodule morphology
│           ├── SHAPPanel.js           # SHAP+GradCAM++ with anatomy zones
│           ├── ClinicalReport.js      # Lung-RADS badge + formatted report
│           ├── ChatAssistant.js       # Doctor AI consultant + quick actions
│           ├── NoduleCandidates.js    # Detected nodule list
│           └── PatientForm.js         # Full patient context form
├── notebooks/training_colab.ipynb
├── docker-compose.yml
└── .env.example
```

---

## ⚡ Quick Start

### Docker (recommended)
```bash
cp .env.example .env
# Edit .env → set ANTHROPIC_API_KEY=sk-ant-...
docker-compose up --build
# Frontend: http://localhost:3000
# API:      http://localhost:5000/api/health
```

### Manual
```bash
# Backend
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # set ANTHROPIC_API_KEY
python app.py

# Frontend (new terminal)
cd frontend
npm install
REACT_APP_API_URL=http://localhost:5000 npm start
```

---

## 🏋 Training

```bash
# Generate synthetic demo dataset
cd backend
python utils/prepare_lidc_dataset.py --demo --output_dir ./data/processed

# Train EfficientNet-B4
python train.py --model efficientnet --epochs 50 --data_dir ./data/processed --save_dir ./saved_models

# Real LIDC-IDRI dataset
python utils/prepare_lidc_dataset.py --lidc_dir /path/to/LIDC-IDRI --output_dir ./data/processed
```

Or use `notebooks/training_colab.ipynb` on Google Colab (T4/A100 GPU).

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | System health |
| POST | `/api/predict` | Prediction + nodule features |
| POST | `/api/shap` | SHAP+GradCAM++ explainability |
| POST | `/api/report` | LLM radiology report |
| POST | `/api/chat` | Doctor AI chat |
| POST | `/api/analyze` | **Full pipeline** (all of the above) |

### Full analysis request
```bash
curl -X POST http://localhost:5000/api/analyze \
  -F "file=@ct_scan.dcm" \
  -F "patient_age=62" \
  -F "patient_sex=Male" \
  -F "smoking_history=Current smoker (≥1 pack/day)" \
  -F "symptoms=hemoptysis, weight loss"
```

---

## 📊 Preprocessing Pipeline

```
DICOM/PNG → HU conversion → Otsu lung segmentation → Convex hull refinement
         → 3-window CLAHE fusion (R=lung, G=mediastinum, B=nodule)
         → Blob nodule detection (HU range + circularity + solidity)
         → Nodule-centered ROI crop → Albumentations augmentation → Tensor
```

## 🔬 SHAP Explainability

```
Tensor → SHAP GradientExplainer (pixel attribution)
       + GradCAM++ (spatial localization, last Conv2d layer)
       → Weighted fusion (55% SHAP + 45% GradCAM++)
       → Bi-cubic resize + Gaussian smoothing
       → Clinical colormap (black→blue→cyan→yellow→red)
       → Annotated overlay (SHAP boxes + nodule circles)
       → Anatomical zone mapping (RUL/RML/RLL/LUL/LLL/Hilar/Apical/Basal)
```

## 📋 LLM Report Sections

1. Clinical Indication
2. CT Technique / Image Quality
3. Pulmonary Findings (HU, morphology, location, diameter)
4. **Lung-RADS 2022 Assessment Category** (1 / 2 / 3 / 4A / 4B / 4X)
5. Differential Diagnosis (adenocarcinoma, SCC, SCLC, granuloma, metastasis)
6. AI Model Analysis (confidence, SHAP zones, nodule features)
7. **Fleischner Society 2017 Recommendation**
8. Impression
9. Disclaimer

## 🩺 Doctor Chat Capabilities

- Differential diagnosis (adenocarcinoma vs SCC vs SCLC vs carcinoid vs benign)
- Biopsy criteria (CT-guided, EBUS, VATS indications)
- PET-CT indications and expected findings
- TNM staging workup
- Fleischner 2017 follow-up interval planning
- SHAP anatomical zone clinical interpretation
- Molecular testing and biomarker discussion

---

## ⚠ Clinical Disclaimer

This system is an AI-assisted clinical decision support tool. It does **not** constitute a radiological diagnosis. All outputs must be reviewed by a qualified radiologist. Clinical decisions must not be based solely on AI model outputs.

---

## 📚 References

- Fleischner Society 2017 Guidelines (MacMahon et al., Radiology 2017)
- ACR Lung-RADS 2022 (American College of Radiology)
- LIDC-IDRI Dataset (TCIA)
- EfficientNet (Tan & Le, ICML 2019)
- SHAP (Lundberg & Lee, NeurIPS 2017)
- GradCAM++ (Chattopadhyay et al., WACV 2018)
