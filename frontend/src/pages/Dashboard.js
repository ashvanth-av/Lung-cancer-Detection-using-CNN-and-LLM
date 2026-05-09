import React, { useState } from "react";
import Navbar from "../components/Navbar";
import UploadZone from "../components/UploadZone";
import PatientForm from "../components/PatientForm";
import PredictionResult from "../components/PredictionResult";
import SHAPPanel from "../components/SHAPPanel";
import ClinicalReport from "../components/ClinicalReport";
import ChatAssistant from "../components/ChatAssistant";
import NoduleCandidates from "../components/NoduleCandidates";
import { analyzeImage } from "../utils/api";

const STEPS = ["Upload CT Scan", "Processing", "Results & Report"];

function StepIndicator({ current }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 0, marginBottom: "1.25rem" }}>
      {STEPS.map((label, i) => (
        <React.Fragment key={i}>
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: "0.3rem" }}>
            <div style={{
              width: 28, height: 28, borderRadius: "50%",
              background: i <= current
                ? "linear-gradient(135deg,var(--accent-blue),var(--accent-cyan))"
                : "var(--bg-card)",
              border: `2px solid ${i <= current ? "var(--accent-blue)" : "var(--border)"}`,
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: "0.75rem", fontWeight: 600,
              color: i <= current ? "white" : "var(--text-muted)",
              transition: "all 0.3s ease",
              boxShadow: i === current ? "var(--glow-blue)" : "none",
            }}>
              {i < current ? "✓" : i + 1}
            </div>
            <span style={{ fontSize: "0.68rem", color: i === current ? "var(--accent-cyan)" : "var(--text-muted)", whiteSpace: "nowrap" }}>
              {label}
            </span>
          </div>
          {i < STEPS.length - 1 && (
            <div style={{
              flex: 1, height: 2, margin: "0 0.5rem", marginBottom: "1.2rem",
              background: i < current
                ? "linear-gradient(90deg,var(--accent-blue),var(--accent-cyan))"
                : "var(--border)",
              transition: "background 0.3s ease",
            }} />
          )}
        </React.Fragment>
      ))}
    </div>
  );
}

const LOADING_MSGS = [
  "Applying DICOM HU conversion…",
  "Running Otsu lung segmentation…",
  "Detecting nodule candidates (blob analysis)…",
  "Building 3-window RGB fusion (lung/mediastinum/nodule)…",
  "CLAHE contrast enhancement…",
  "Extracting nodule-centered ROI…",
  "Running EfficientNet-B4 + SE-attention…",
  "Test-Time Augmentation (5-view TTA)…",
  "Computing SHAP GradientExplainer attribution…",
  "Running GradCAM++ spatial localization…",
  "Fusing SHAP + GradCAM++ heatmaps…",
  "Mapping attribution to anatomical zones…",
  "Generating Lung-RADS / Fleischner assessment…",
  "Generating structured radiology report with Claude…",
];

export default function Dashboard() {
  const [file, setFile]                   = useState(null);
  const [patientContext, setPatientContext] = useState({});
  const [loading, setLoading]             = useState(false);
  const [progress, setProgress]           = useState(0);
  const [loadingMsg, setLoadingMsg]       = useState("");
  const [results, setResults]             = useState(null);
  const [error, setError]                 = useState(null);

  const step = !file ? 0 : !results ? 1 : 2;

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResults(null);

    let msgIdx = 0;
    setLoadingMsg(LOADING_MSGS[0]);
    const interval = setInterval(() => {
      msgIdx = (msgIdx + 1) % LOADING_MSGS.length;
      setLoadingMsg(LOADING_MSGS[msgIdx]);
    }, 1800);

    try {
      const data = await analyzeImage(file, patientContext, (pct) => setProgress(pct));
      if (data.success) {
        setResults(data);
      } else {
        setError(data.error || "Analysis failed");
      }
    } catch (err) {
      setError(err.response?.data?.error || err.message || "Network error — is the backend running?");
    } finally {
      clearInterval(interval);
      setLoading(false);
      setProgress(0);
    }
  };

  const handleReset = () => {
    setFile(null);
    setResults(null);
    setError(null);
    setPatientContext({});
  };

  return (
    <div style={{ minHeight: "100vh", background: "var(--bg-primary)", display: "flex", flexDirection: "column" }}>
      <Navbar />

      <main style={{ flex: 1, padding: "1.25rem 1.5rem", maxWidth: 1500, margin: "0 auto", width: "100%" }}>
        {/* Title */}
        <div style={{ marginBottom: "1rem" }}>
          <h1 style={{ fontSize: "1.25rem", fontWeight: 700, color: "var(--text-primary)", marginBottom: "0.2rem" }}>
            Lung Cancer Detection — Clinical Decision Support
          </h1>
          <p style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>
            DICOM/PNG upload · 3-window preprocessing · EfficientNet-B4 + TTA · SHAP+GradCAM++ · Lung-RADS/Fleischner report · Doctor AI Chat
          </p>
        </div>

        <StepIndicator current={step} />

        <div style={{ display: "grid", gridTemplateColumns: "320px 1fr", gap: "1rem" }}>

          {/* ── Left column ── */}
          <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>

            {/* Upload */}
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
                <span style={{ fontWeight: 600, fontSize: "0.85rem", color: "var(--text-primary)" }}>CT Image Upload</span>
                {file && (
                  <button className="btn btn-ghost" onClick={handleReset}
                    style={{ fontSize: "0.68rem", padding: "0.2rem 0.55rem" }}>
                    Clear
                  </button>
                )}
              </div>
              <UploadZone onFileSelected={setFile} disabled={loading} />
              {file && (
                <div style={{
                  marginTop: "0.5rem", padding: "0.4rem 0.65rem",
                  background: "var(--bg-secondary)", borderRadius: "var(--radius-sm)",
                  fontSize: "0.72rem", fontFamily: "var(--font-mono)",
                  color: "var(--accent-cyan)", border: "1px solid var(--border)",
                  display: "flex", gap: "0.5rem", overflow: "hidden",
                }}>
                  <span style={{ color: "var(--text-muted)", flexShrink: 0 }}>File:</span>
                  <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{file.name}</span>
                  <span style={{ color: "var(--text-muted)", flexShrink: 0 }}>{(file.size / 1024).toFixed(0)} KB</span>
                </div>
              )}
            </div>

            {/* Patient form */}
            <div className="card">
              <PatientForm context={patientContext} onChange={setPatientContext} />
            </div>

            {/* Analyze button */}
            <button
              className="btn btn-primary"
              onClick={handleAnalyze}
              disabled={!file || loading}
              style={{ width: "100%", padding: "0.75rem", fontSize: "0.9rem", fontWeight: 600, justifyContent: "center" }}
            >
              {loading
                ? <><div className="spinner" style={{ width: 15, height: 15 }} />Analyzing…</>
                : <>🔬 Run Full Analysis</>}
            </button>

            {/* Progress card */}
            {loading && (
              <div className="card" style={{ padding: "0.75rem" }}>
                <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginBottom: "0.45rem" }}>
                  {loadingMsg}
                </div>
                <div className="progress-bar">
                  <div className="progress-fill" style={{
                    width: progress ? `${progress}%` : "55%",
                    animation: progress ? "none" : "shimmer 1.8s infinite",
                  }} />
                </div>
                <div style={{ fontSize: "0.65rem", color: "var(--text-muted)", marginTop: "0.3rem" }}>
                  Preprocessing → EfficientNet → SHAP+GradCAM++ → Report
                </div>
              </div>
            )}

            {/* Error */}
            {error && (
              <div style={{
                padding: "0.65rem 0.75rem",
                background: "rgba(239,68,68,0.07)", border: "1px solid rgba(239,68,68,0.22)",
                borderRadius: "var(--radius-sm)", fontSize: "0.78rem", color: "#f87171",
              }}>
                <strong>Error:</strong> {error}
              </div>
            )}

            {/* Nodule candidates (populated after analysis) */}
            {results && (
              <NoduleCandidates candidates={results.nodule_candidates} />
            )}

            {/* System info */}
            <div className="card" style={{ fontSize: "0.72rem" }}>
              <div style={{ color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.06em", fontSize: "0.65rem", marginBottom: "0.4rem" }}>
                Pipeline Info
              </div>
              {[
                ["Backbone",     "EfficientNet-B4"],
                ["Head",         "SE-Attention + 3-layer MLP"],
                ["Windows",      "Lung / Mediastinum / Nodule"],
                ["Preprocessing","3-ch CLAHE fusion + Otsu seg"],
                ["Inference",    "TTA 5-view + temperature scaling"],
                ["XAI",          "SHAP GradientExplainer + GradCAM++"],
                ["Report LLM",   "Claude (Anthropic)"],
                ["Guidelines",   "Lung-RADS 2022 + Fleischner 2017"],
                ["Dataset",      "LIDC-IDRI"],
              ].map(([k, v]) => (
                <div key={k} style={{
                  display: "flex", justifyContent: "space-between",
                  padding: "0.22rem 0", borderBottom: "1px solid var(--border)",
                }}>
                  <span style={{ color: "var(--text-muted)" }}>{k}</span>
                  <span style={{ fontFamily: "var(--font-mono)", color: "var(--accent-cyan)", fontSize: "0.68rem" }}>{v}</span>
                </div>
              ))}
            </div>
          </div>

          {/* ── Right column ── */}
          <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>

            {/* Empty state */}
            {!results && !loading && (
              <div style={{
                flex: 1, display: "flex", flexDirection: "column",
                alignItems: "center", justifyContent: "center",
                padding: "3rem", background: "var(--bg-card)",
                borderRadius: "var(--radius)", border: "1px solid var(--border)", minHeight: 420,
              }}>
                <div style={{ fontSize: "4rem", marginBottom: "1rem" }}>🫁</div>
                <div style={{ fontWeight: 700, color: "var(--text-primary)", marginBottom: "0.4rem", fontSize: "1.1rem" }}>
                  Upload a CT Scan to Begin
                </div>
                <div style={{ color: "var(--text-muted)", fontSize: "0.8rem", textAlign: "center", maxWidth: 360, lineHeight: 1.7 }}>
                  The pipeline runs: 3-window preprocessing → nodule detection →
                  EfficientNet-B4 classification → SHAP+GradCAM++ heatmaps →
                  anatomical zone labeling → Lung-RADS/Fleischner report → Doctor AI Chat.
                </div>
                <div style={{ marginTop: "1.5rem", display: "flex", flexWrap: "wrap", gap: "0.5rem", justifyContent: "center" }}>
                  {["CLAHE Fusion","Otsu Seg","Nodule Detection","EfficientNet-B4","TTA","SHAP+GradCAM++","Lung-RADS","Fleischner","Claude Chat"].map(t => (
                    <span key={t} style={{
                      padding: "0.25rem 0.65rem",
                      background: "var(--bg-secondary)", border: "1px solid var(--border)",
                      borderRadius: "20px", fontSize: "0.68rem", color: "var(--text-muted)",
                    }}>{t}</span>
                  ))}
                </div>
              </div>
            )}

            {/* Skeleton while loading */}
            {loading && !results && (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.85rem" }}>
                  <div className="skeleton" style={{ height: 320, borderRadius: "var(--radius)" }} />
                  <div className="skeleton" style={{ height: 320, borderRadius: "var(--radius)" }} />
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.85rem" }}>
                  <div className="skeleton" style={{ height: 280, borderRadius: "var(--radius)" }} />
                  <div className="skeleton" style={{ height: 280, borderRadius: "var(--radius)" }} />
                </div>
              </div>
            )}

            {/* Results grid */}
            {results && (
              <>
                {/* Row 1: Prediction + SHAP */}
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.85rem" }}>
                  <PredictionResult result={results.prediction} />
                  <SHAPPanel shapData={results.shap} />
                </div>

                {/* Row 2: Report + Chat */}
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.85rem" }}>
                  <ClinicalReport report={results.report} isLoading={false} />
                  <ChatAssistant
                    prediction={results.prediction}
                    shapInfo={results.shap}
                    patientContext={results.patient_context || patientContext || {}}
                    report={results.report || ""}
                    disabled={false}
                  />
                </div>
              </>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
