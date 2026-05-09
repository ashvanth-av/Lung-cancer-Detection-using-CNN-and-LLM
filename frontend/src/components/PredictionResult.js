import React from "react";

function Bar({ label, value, color, mono = false }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem" }}>
        <span style={{ color: "var(--text-secondary)" }}>{label}</span>
        <span style={{ fontFamily: "var(--font-mono)", color, fontWeight: 500 }}>{value.toFixed(1)}%</span>
      </div>
      <div className="progress-bar">
        <div style={{ height: "100%", width: `${value}%`, background: color, borderRadius: 2, transition: "width 0.9s ease" }} />
      </div>
    </div>
  );
}

function NoduleTag({ type }) {
  const map = {
    "ground-glass": { color: "#38bdf8", bg: "rgba(56,189,248,0.12)" },
    "part-solid":   { color: "#a78bfa", bg: "rgba(167,139,250,0.12)" },
    "solid":        { color: "#f87171", bg: "rgba(248,113,113,0.12)" },
    "calcified":    { color: "#34d399", bg: "rgba(52,211,153,0.12)" },
  };
  const s = map[type] || map["solid"];
  return (
    <span style={{
      padding: "0.2rem 0.6rem", borderRadius: "20px",
      fontSize: "0.7rem", fontWeight: 600, letterSpacing: "0.04em",
      background: s.bg, color: s.color,
      border: `1px solid ${s.color}40`,
    }}>
      {type?.replace("-", "-")}
    </span>
  );
}

export default function PredictionResult({ result }) {
  if (!result) return null;
  const { prediction, confidence, probabilities, malignancy_score, nodule_features } = result;
  const isMal = prediction === "Malignant";
  const mainColor = isMal ? "var(--accent-red)" : "var(--accent-green)";
  const pct = Math.round(malignancy_score * 100);
  const riskLabel = pct >= 70 ? "HIGH" : pct >= 45 ? "MODERATE" : pct >= 20 ? "LOW-MODERATE" : "LOW";
  const badgeClass = pct >= 70 ? "badge-high" : pct >= 45 ? "badge-moderate" : "badge-low";
  const primary = nodule_features?.primary;

  return (
    <div className="card fade-in" style={{
      boxShadow: isMal ? "0 0 30px rgba(239,68,68,0.18)" : "0 0 30px rgba(16,185,129,0.15)",
      borderColor: isMal ? "rgba(239,68,68,0.3)" : "rgba(16,185,129,0.3)",
    }}>
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginBottom: "1rem" }}>
        <div style={{
          width: 44, height: 44, borderRadius: "50%",
          background: isMal ? "rgba(239,68,68,0.12)" : "rgba(16,185,129,0.12)",
          border: `2px solid ${mainColor}`,
          display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1.2rem",
        }}>
          {isMal ? "⚠" : "✓"}
        </div>
        <div style={{ flex: 1 }}>
          <div style={{ fontSize: "0.65rem", color: "var(--text-muted)", letterSpacing: "0.08em", textTransform: "uppercase" }}>EfficientNet-B4 + TTA</div>
          <div style={{ fontSize: "1.25rem", fontWeight: 700, color: mainColor, lineHeight: 1.2 }}>{prediction}</div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: "0.65rem", color: "var(--text-muted)" }}>Confidence</div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: "1.05rem", fontWeight: 600 }}>{confidence.toFixed(1)}%</div>
        </div>
      </div>

      {/* Risk meter */}
      <div style={{ marginBottom: "1rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.4rem" }}>
          <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Malignancy Risk</span>
          <span className={`badge ${badgeClass}`}>{riskLabel}</span>
        </div>
        <div className="risk-meter">
          <div style={{
            height: "100%", width: `${pct}%`, borderRadius: 4,
            background: pct >= 70 ? "linear-gradient(90deg,#f59e0b,#ef4444)" : pct >= 45 ? "linear-gradient(90deg,#10b981,#f59e0b)" : "linear-gradient(90deg,#10b981,#34d399)",
            transition: "width 0.9s ease",
          }} />
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "var(--text-muted)", marginTop: "0.25rem" }}>
          <span>0%</span>
          <span style={{ fontFamily: "var(--font-mono)", color: mainColor, fontWeight: 600 }}>{pct}%</span>
          <span>100%</span>
        </div>
      </div>

      {/* Probabilities */}
      <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", marginBottom: "1rem" }}>
        <Bar label="Benign Probability"    value={probabilities.Benign}    color="var(--accent-green)" />
        <Bar label="Malignant Probability" value={probabilities.Malignant} color="var(--accent-red)" />
      </div>

      {/* Nodule morphology */}
      {primary && (
        <div style={{
          padding: "0.75rem",
          background: "var(--bg-secondary)",
          borderRadius: "var(--radius-sm)",
          border: "1px solid var(--border)",
          marginBottom: "0.75rem",
        }}>
          <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.06em", marginBottom: "0.5rem" }}>
            Nodule Morphology
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", marginBottom: "0.5rem" }}>
            <NoduleTag type={primary.nodule_type} />
            <span style={{ fontSize: "0.72rem", color: "var(--text-secondary)", background: "var(--bg-card)", padding: "0.2rem 0.5rem", borderRadius: "12px", border: "1px solid var(--border)" }}>
              ⌀ {primary.diameter_mm}mm
            </span>
            <span style={{ fontSize: "0.72rem", color: "var(--text-secondary)", background: "var(--bg-card)", padding: "0.2rem 0.5rem", borderRadius: "12px", border: "1px solid var(--border)" }}>
              HU {primary.mean_hu}
            </span>
          </div>
          <div style={{ fontSize: "0.72rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
            {primary.type_description}
          </div>
          <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.4rem" }}>
            {[["Circularity", primary.circularity], ["Solidity", primary.solidity], ["Suspicion", primary.suspicion_score]].map(([k, v]) => (
              <div key={k} style={{ flex: 1, textAlign: "center", background: "var(--bg-card)", borderRadius: 6, padding: "0.3rem" }}>
                <div style={{ fontSize: "0.6rem", color: "var(--text-muted)", textTransform: "uppercase" }}>{k}</div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.8rem", color: "var(--accent-cyan)" }}>{v?.toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Lung density description */}
      {nodule_features?.lung_density && (
        <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", fontStyle: "italic", marginBottom: "0.75rem" }}>
          {nodule_features.lung_density}
        </div>
      )}

      {/* Footer pills */}
      <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", paddingTop: "0.6rem", borderTop: "1px solid var(--border)" }}>
        {[["Model", "EfficientNet-B4"], ["TTA", result.tta_used ? "5-view" : "off"], ["XAI", "SHAP+GradCAM++"], ["Acc", "~97%"]].map(([k, v]) => (
          <div key={k} style={{ padding: "0.3rem 0.6rem", background: "var(--bg-secondary)", borderRadius: 20, display: "flex", gap: "0.3rem", alignItems: "center" }}>
            <span style={{ fontSize: "0.62rem", color: "var(--text-muted)", textTransform: "uppercase" }}>{k}</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.72rem", color: "var(--accent-cyan)" }}>{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
