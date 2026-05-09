import axios from "axios";

const BASE_URL = process.env.REACT_APP_API_URL || "";

// Full /analyze runs preprocess + TTA + SHAP/GradCAM++ + LLM; CPU runs often exceed 2+ minutes.
const DEFAULT_TIMEOUT_MS = 20 * 60 * 1000; // 20 minutes
const HEALTH_TIMEOUT_MS = 15000;

const api = axios.create({
  baseURL: `${BASE_URL}/api`,
  timeout: DEFAULT_TIMEOUT_MS,
});

// ── Helper to build FormData with file + patient fields ───────────────────────
function buildFormData(file, patientContext = {}) {
  const fd = new FormData();
  fd.append("file", file);
  if (patientContext.age) fd.append("patient_age", patientContext.age);
  if (patientContext.sex) fd.append("patient_sex", patientContext.sex);
  if (patientContext.smokingHistory) fd.append("smoking_history", patientContext.smokingHistory);
  if (patientContext.prior_imaging) fd.append("prior_imaging", patientContext.prior_imaging);
  if (patientContext.symptoms) fd.append("symptoms", patientContext.symptoms);
  return fd;
}

// ── API calls ─────────────────────────────────────────────────────────────────
export const checkHealth = () =>
  api.get("/health", { timeout: HEALTH_TIMEOUT_MS }).then((r) => r.data);

export const analyzeImage = (file, patientContext = {}, onProgress) => {
  const fd = buildFormData(file, patientContext);
  return api
    .post("/analyze", fd, {
      headers: { "Content-Type": "multipart/form-data" },
      onUploadProgress: (e) => onProgress && onProgress(Math.round((e.loaded * 100) / e.total)),
    })
    .then((r) => r.data);
};

export const predictOnly = (file, patientContext = {}) => {
  const fd = buildFormData(file, patientContext);
  return api
    .post("/predict", fd, { headers: { "Content-Type": "multipart/form-data" } })
    .then((r) => r.data);
};

export const generateSHAP = (file, patientContext = {}) => {
  const fd = buildFormData(file, patientContext);
  return api
    .post("/shap", fd, { headers: { "Content-Type": "multipart/form-data" } })
    .then((r) => r.data);
};

export const generateReport = (prediction, shapInfo, patientContext = {}) =>
  api
    .post("/report", { prediction, shap_info: shapInfo, patient_context: patientContext })
    .then((r) => r.data);

export const chatWithAssistant = (
  message,
  prediction,
  shapInfo,
  history = [],
  patientContext = {},
  report = ""
) =>
  api
    .post("/chat", {
      message,
      prediction,
      shap_info: shapInfo,
      history,
      patient_context: patientContext,
      report,
    })
    .then((r) => r.data);
