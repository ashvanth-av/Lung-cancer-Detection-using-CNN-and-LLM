"""
Enhanced Clinical Decision Support Module v2
─────────────────────────────────────────────
Improvements over v1:
  • Rich medical terminology: Fleischner Society criteria, Lung-RADS scoring
  • Nodule morphology section (texture, HU, margins, location)
  • Anatomical zone interpretation from SHAP regions
  • Doctor-facing chat: handles differential diagnosis, follow-up planning,
    biopsy criteria, staging questions, TNM notation
  • Structured JSON + markdown report generation
  • Multi-turn context persistence with clinical memory
  • Fallback rule-based report aligned with ACR Lung-RADS 2022
"""

import anthropic
import json
from typing import Optional, List
from config import config


# ── System prompts ─────────────────────────────────────────────────────────────
REPORT_SYSTEM_PROMPT = """You are an expert AI radiologist and pulmonologist clinical decision support system specializing in lung cancer detection from CT scans.

You generate structured radiology reports from deep learning model outputs, SHAP explainability data, and patient context.

STRICT GUIDELINES:
1. Use precise radiological terminology (Fleischner Society nomenclature, Lung-RADS criteria, TNM staging when relevant).
2. Describe nodule features: size, density (HU values), morphology (spiculated/lobulated/smooth), location (lobe/segment), type (solid/part-solid/GGO/calcified).
3. Apply Lung-RADS 2022 scoring: 1 (negative), 2 (benign), 3 (probably benign), 4A/4B/4X (suspicious).
4. Apply Fleischner Society 2017 guidelines for follow-up recommendations based on nodule size and patient risk.
5. Reference SHAP anatomical zones by proper lobe/segment names (RUL, RML, RLL, LUL, LLL, lingula).
6. Quantify uncertainty: distinguish model-confident findings from borderline cases.
7. Never state a definitive cancer diagnosis; state "findings suspicious for malignancy" or "malignant features identified."
8. Always recommend radiologist review and correlate with clinical history.
9. Keep the report structured, precise, and between 350–500 words.

REQUIRED REPORT SECTIONS:
1. Clinical Indication
2. CT Technique / Image Quality
3. Pulmonary Findings (nodule description with HU, morphology, location)
4. Lung-RADS Assessment Category
5. Differential Diagnosis
6. AI Model Analysis (confidence, SHAP attribution, anatomical zones)
7. Fleischner Society Recommendation
8. Impression
9. Disclaimer
"""

DOCTOR_CHAT_SYSTEM_PROMPT = """You are an expert pulmonologist and thoracic radiologist AI assistant engaged in a clinical consultation with a physician.

You have access to the AI analysis results for the current CT scan case.

CAPABILITIES:
- Explain findings using clinical terminology (TNM staging, Lung-RADS, Fleischner criteria)
- Discuss differential diagnosis (adenocarcinoma, squamous cell, SCLC, carcinoid, metastasis, benign granuloma)
- Guide biopsy decisions (CT-guided biopsy, EBUS, VATS criteria)
- Explain SHAP heatmap findings in terms of anatomical features
- Discuss PET-CT indications, molecular testing, and staging workup
- Answer questions about follow-up intervals per Fleischner 2017 / Lung-RADS 2022
- Provide literature references when appropriate

TONE: Professional, precise, evidence-based. You are peer-consulting with a physician.
Always clarify you are an AI assistant and final clinical decisions rest with the treating physician.

RESPONSE FORMAT FOR CHAT:
1) Case interpretation (2-4 bullets tied to model + SHAP findings)
2) Clinical implication (differential + risk framing)
3) Recommended next steps (imaging, tissue, labs, referrals)
4) Follow-up interval (Lung-RADS/Fleischner when applicable)
5) Brief caveat (AI-assist only)
"""


class ClinicalReportGenerator:
    """
    Generates rich structured radiology reports and supports doctor-facing
    clinical chat using Anthropic Claude.
    """

    LUNG_RADS = {
        (0, 6):   ("1", "Negative — no nodule or definitely benign nodule"),
        (6, 8):   ("2", "Benign appearance or behaviour"),
        (8, 15):  ("3", "Probably benign — short-term follow-up (6 months)"),
        (15, 30): ("4A","Suspicious — 3-month follow-up CT"),
        (30, 60): ("4B","Highly suspicious — PET-CT or tissue sampling"),
        (60, 101):("4X","Very highly suspicious — additional workup"),
    }

    FLEISCHNER_LOW_RISK = {
        (0, 6):   "No routine follow-up (Fleischner 2017, low-risk, <6mm solid)",
        (6, 8):   "Optional CT at 12 months",
        (8, 15):  "CT at 6–12 months, then 18–24 months",
        (15, 101):"CT at 3 months, PET-CT, or tissue sampling",
    }

    FLEISCHNER_HIGH_RISK = {
        (0, 6):   "Optional CT at 12 months (high-risk patient)",
        (6, 8):   "CT at 6–12 months then 18–24 months",
        (8, 15):  "CT at 3–6 months then 18–24 months",
        (15, 101):"CT at 3 months, PET-CT, or tissue sampling",
    }

    def __init__(self, api_key: Optional[str] = None, model: str = None):
        self.api_key = api_key or config.ANTHROPIC_API_KEY
        self.model   = model   or config.LLM_MODEL
        self._client = None
        # Try requested model first, then known compatible fallback aliases.
        self.fallback_models = [
            self.model,
            "claude-sonnet-4-5",
            "claude-3-5-sonnet-latest",
        ]

    @property
    def client(self):
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    def _call_llm(self, system_prompt: str, messages: List[dict], max_tokens: int):
        """
        Calls Anthropic with resilient model fallback. This avoids frequent
        silent degradation to rule-based fallback when a model alias is unavailable.
        """
        last_err = None
        tried = set()
        for model_name in self.fallback_models:
            if not model_name or model_name in tried:
                continue
            tried.add(model_name)
            try:
                return self.client.messages.create(
                    model=model_name,
                    max_tokens=max_tokens,
                    temperature=0.2,
                    system=system_prompt,
                    messages=messages,
                )
            except Exception as e:
                last_err = e
        if last_err:
            raise last_err
        raise RuntimeError("No usable LLM model configured.")

    # ── Lung-RADS helpers ──────────────────────────────────────────────────────
    def _lung_rads(self, diameter_mm: float) -> tuple:
        for (lo, hi), val in self.LUNG_RADS.items():
            if lo <= diameter_mm < hi:
                return val
        return ("1", "Negative")

    def _fleischner(self, diameter_mm: float, high_risk: bool) -> str:
        table = self.FLEISCHNER_HIGH_RISK if high_risk else self.FLEISCHNER_LOW_RISK
        for (lo, hi), rec in table.items():
            if lo <= diameter_mm < hi:
                return rec
        return "Clinical correlation required"

    # ── Report generation ──────────────────────────────────────────────────────
    def generate_report(self, prediction: dict, shap_info: dict,
                         patient_context: Optional[dict] = None) -> str:
        prompt = self._build_report_prompt(prediction, shap_info, patient_context)
        try:
            msg = self._call_llm(
                REPORT_SYSTEM_PROMPT,
                [{"role": "user", "content": prompt}],
                max_tokens=900,
            )
            return msg.content[0].text
        except Exception:
            return self._fallback_report(prediction, shap_info, patient_context)

    def _build_report_prompt(self, prediction: dict, shap_info: dict,
                              patient_context: Optional[dict]) -> str:
        pred         = prediction.get("prediction", "Unknown")
        conf         = prediction.get("confidence", 0)
        mal          = prediction.get("malignancy_score", 0) * 100
        benign_p     = prediction.get("probabilities", {}).get("Benign", 0)
        mal_p        = prediction.get("probabilities", {}).get("Malignant", 0)
        nf           = prediction.get("nodule_features", {})
        primary      = nf.get("primary") or {}
        tta          = prediction.get("tta_used", False)

        # Risk level
        if mal >= 70:   risk = "HIGH"
        elif mal >= 45: risk = "MODERATE"
        elif mal >= 20: risk = "LOW-MODERATE"
        else:           risk = "LOW"

        # Nodule details
        diam    = primary.get("diameter_mm", 0)
        ntype   = primary.get("nodule_type", "solid")
        mean_hu = primary.get("mean_hu", 0)
        circ    = primary.get("circularity", 0)
        sol     = primary.get("solidity", 0)
        type_desc = primary.get("type_description", "")
        nod_desc  = nf.get("description", "No nodule description available")
        lung_dens = nf.get("lung_density", "")

        # SHAP regions
        regions = shap_info.get("top_regions", [])
        region_text = ""
        for i, r in enumerate(regions[:4]):
            zone = r.get("anatomical_label", f"Region {i+1}")
            desc = r.get("anatomical_description", "")
            score = r.get("score", 0) * 100
            region_text += f"  • {zone} — importance {score:.1f}% ({desc})\n"

        # Lung-RADS
        lr_cat, lr_desc = self._lung_rads(diam)
        # Fleischner (high risk if smoker or age>65)
        is_high_risk = False
        if patient_context:
            age = patient_context.get("age", "0")
            smoke = patient_context.get("smoking_history", "")
            is_high_risk = int(age) > 65 if str(age).isdigit() else False
            is_high_risk = is_high_risk or ("current" in smoke.lower() or "≥15" in smoke)
        fleischner_rec = self._fleischner(diam, is_high_risk)

        patient_text = ""
        if patient_context:
            patient_text = f"""
PATIENT CONTEXT:
- Age: {patient_context.get('age', 'N/A')}
- Sex: {patient_context.get('sex', 'Not specified')}
- Smoking History: {patient_context.get('smoking_history', 'Not specified')}
- Symptoms: {patient_context.get('symptoms', 'Not reported')}
- Prior Imaging: {patient_context.get('prior_imaging', 'None provided')}
"""

        prompt = f"""Generate a detailed radiology report for the following CT scan AI analysis:

DEEP LEARNING MODEL OUTPUT:
- Model: EfficientNet-B4 with SE-attention + TTA={tta}
- Classification: {pred}
- Malignancy Probability: {mal_p:.1f}%  |  Benign Probability: {benign_p:.1f}%
- Model Confidence: {conf:.1f}%
- Overall Risk Level: {risk}

AUTOMATED NODULE ANALYSIS:
- Primary nodule: {nod_desc}
- Nodule type: {ntype} ({type_desc})
- Diameter: {diam}mm
- Mean HU: {mean_hu:.0f}
- Circularity: {circ:.3f}  |  Solidity: {sol:.3f}
- Nodule count: {nf.get('count', 0)}
- {lung_dens}

LUNG-RADS PRE-ASSESSMENT:
- Category {lr_cat}: {lr_desc}

FLEISCHNER 2017 GUIDANCE:
- {fleischner_rec} ({"high-risk" if is_high_risk else "low-risk"} patient profile)

SHAP + GradCAM++ ATTRIBUTION:
- Mean importance: {shap_info.get('mean_importance', 0)*100:.1f}%
- Peak importance: {shap_info.get('max_importance', 0)*100:.1f}%
Top anatomical zones by SHAP attribution:
{region_text}
{patient_text}

Generate the full structured radiology report using the sections defined in your system instructions.
Use proper radiological nomenclature throughout (RUL/RML/RLL/LUL/LLL, spiculated/lobulated/smooth margins, GGO/SSN/PSN/solid, Fleischner Society criteria, Lung-RADS 2022).
"""
        return prompt

    # ── Doctor chat ────────────────────────────────────────────────────────────
    def generate_chat_response(self, user_message: str, prediction: dict,
                                shap_info: dict, chat_history: List[dict],
                                patient_context: Optional[dict] = None,
                                prior_report: str = "") -> str:
        nf      = prediction.get("nodule_features", {})
        primary = nf.get("primary") or {}
        top_regions = shap_info.get("top_regions", [])
        region_lines = []
        for r in top_regions[:3]:
            region_lines.append(
                f"- {r.get('anatomical_label','N/A')} "
                f"(importance {r.get('score', 0) * 100:.1f}%, "
                f"{r.get('anatomical_description','no description')})"
            )

        patient_block = ""
        if patient_context:
            patient_block = f"""
Patient:
- Age: {patient_context.get('age', 'N/A')}
- Sex: {patient_context.get('sex', 'N/A')}
- Smoking: {patient_context.get('smoking_history', 'Not specified')}
- Symptoms: {patient_context.get('symptoms', 'Not reported')}
- Prior imaging: {patient_context.get('prior_imaging', 'None provided')}
"""

        has_heatmap = bool(shap_info.get("heatmap_b64"))
        context_block = f"""[Active Case Context]
Classification: {prediction.get('prediction','N/A')} | Confidence: {prediction.get('confidence',0):.1f}%
Malignancy probability: {prediction.get('malignancy_score',0)*100:.1f}%
Nodule: {primary.get('diameter_mm','?')}mm {primary.get('nodule_type','?')}-type, HU={primary.get('mean_hu','?')}
Top SHAP zone: {shap_info.get('top_regions',[{}])[0].get('anatomical_label','N/A') if shap_info.get('top_regions') else 'N/A'}
SHAP peak/mean: {shap_info.get('max_importance', 0)*100:.1f}% / {shap_info.get('mean_importance', 0)*100:.1f}%
SHAP top regions:
{chr(10).join(region_lines) if region_lines else "- N/A"}
Heatmap payload available: {"yes" if has_heatmap else "no"}
{patient_block}
---
"""
        report_block = ""
        if prior_report:
            report_block = f"""
[Prior Structured Report]
{prior_report[:1200]}
---
"""
        # Prepend context only to first user message (avoid token bloat)
        if not chat_history:
            first_content = context_block + report_block + user_message
        else:
            first_content = user_message

        messages = chat_history + [{"role": "user", "content": first_content}]

        try:
            resp = self._call_llm(
                DOCTOR_CHAT_SYSTEM_PROMPT,
                messages,
                max_tokens=700,
            )
            return resp.content[0].text
        except Exception:
            return self._fallback_chat(user_message, prediction)

    # ── Fallback (rule-based, ACR Lung-RADS aligned) ──────────────────────────
    def _fallback_report(self, prediction: dict, shap_info: dict,
                          patient_context: Optional[dict]) -> str:
        nf      = prediction.get("nodule_features", {})
        primary = nf.get("primary") or {}
        mal     = prediction.get("malignancy_score", 0) * 100
        conf    = prediction.get("confidence", 0)
        pred    = prediction.get("prediction", "Unknown")
        diam    = primary.get("diameter_mm", 0)
        ntype   = primary.get("nodule_type", "solid")
        mean_hu = primary.get("mean_hu", 0)
        circ    = primary.get("circularity", 0)

        border = "spiculated" if circ < 0.4 else ("lobulated" if circ < 0.7 else "smooth/well-defined")
        lr_cat, lr_desc = self._lung_rads(diam)
        fleisch = self._fleischner(diam, False)

        top_zone = ""
        if shap_info.get("top_regions"):
            top_zone = shap_info["top_regions"][0].get("anatomical_label", "")

        if mal >= 70:
            diff_dx = "Primary lung malignancy (adenocarcinoma, squamous cell carcinoma, or SCLC) versus pulmonary metastasis."
            urgency = "PET-CT and multidisciplinary oncology review strongly recommended."
        elif mal >= 45:
            diff_dx = "Indeterminate nodule — differential includes atypical adenomatous hyperplasia (AAH), adenocarcinoma in situ (AIS), minimally invasive adenocarcinoma (MIA), or infectious/inflammatory aetiology."
            urgency = "Short-interval follow-up CT (3 months) and pulmonology referral recommended."
        elif mal >= 20:
            diff_dx = "Probably benign — consider granuloma (sarcoidosis, histoplasmosis), hamartoma, or early AAH."
            urgency = "Follow-up CT per Fleischner Society guidelines."
        else:
            diff_dx = "Benign aetiology most likely — granuloma, calcified hamartoma, or intrapulmonary lymph node."
            urgency = "Routine annual low-dose CT screening if high-risk patient."

        return f"""**RADIOLOGY REPORT — AI-Assisted Lung CT Analysis**

**CLINICAL INDICATION**
Lung nodule evaluation via AI-assisted CT analysis.

**PULMONARY FINDINGS**
A {ntype}-type pulmonary nodule is identified, measuring approximately {diam}mm in diameter, with {border} margins (circularity index {circ:.2f}). Mean attenuation: {mean_hu:.0f} HU.
{f'Predominant location: {top_zone}.' if top_zone else ''}
{nf.get('lung_density', '')}

**LUNG-RADS ASSESSMENT**
Category {lr_cat} — {lr_desc}

**AI MODEL ANALYSIS**
- EfficientNet-B4 classification: **{pred}**
- Malignancy probability: **{mal:.1f}%** | Model confidence: {conf:.1f}%
- SHAP mean attribution: {shap_info.get('mean_importance',0)*100:.1f}% | Peak: {shap_info.get('max_importance',0)*100:.1f}%

**DIFFERENTIAL DIAGNOSIS**
{diff_dx}

**FLEISCHNER SOCIETY 2017 RECOMMENDATION**
{fleisch}

**IMPRESSION**
{"High-risk pulmonary nodule with imaging features suspicious for malignancy." if mal >= 70 else ("Indeterminate pulmonary nodule requiring follow-up." if mal >= 45 else "Likely benign pulmonary nodule; follow-up per guidelines.")} {urgency}

---
⚠ **DISCLAIMER**: This report is generated by an AI decision support system (EfficientNet-B4 + SHAP). It does not constitute a radiological diagnosis. All findings must be reviewed and reported by a qualified radiologist. Clinical management should not be based solely on AI outputs.
"""

    def _fallback_chat(self, message: str, prediction: dict) -> str:
        mal  = prediction.get("malignancy_score", 0) * 100
        pred = prediction.get("prediction", "Unknown")
        return (
            f"Based on the current analysis ({pred}, malignancy probability {mal:.1f}%), "
            f"I'm unable to connect to the AI service to answer: '{message}'. "
            "Please consult the generated report and a qualified pulmonologist or thoracic radiologist."
        )
