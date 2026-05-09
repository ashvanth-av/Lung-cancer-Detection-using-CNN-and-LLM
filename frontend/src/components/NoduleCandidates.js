import React from "react";

const TYPE_COLORS = {
  "ground-glass": "#38bdf8",
  "part-solid":   "#a78bfa",
  "solid":        "#f87171",
  "calcified":    "#34d399",
};

export default function NoduleCandidates({ candidates }) {
  if (!candidates || candidates.length === 0) {
    return (
      <div className="card" style={{ textAlign: "center", padding: "1.25rem", color: "var(--text-muted)", fontSize: "0.8rem" }}>
        <div style={{ fontSize: "1.8rem", marginBottom: "0.4rem" }}>🔍</div>
        No discrete nodule candidates detected by automated analysis.
        <div style={{ fontSize: "0.7rem", marginTop: "0.3rem" }}>
          Prediction is based on overall lung parenchymal features.
        </div>
      </div>
    );
  }

  return (
    <div className="card fade-in">
      <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", marginBottom: "0.75rem" }}>
        <div style={{
          width: 32, height: 32, borderRadius: 8,
          background: "rgba(245,158,11,0.12)", border: "1px solid rgba(245,158,11,0.3)",
          display: "flex", alignItems: "center", justifyContent: "center", fontSize: "0.9rem",
        }}>🫁</div>
        <div>
          <div style={{ fontWeight: 600, fontSize: "0.85rem", color: "var(--text-primary)" }}>
            Nodule Candidates
          </div>
          <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>
            {candidates.length} detected · Sorted by suspicion score
          </div>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem", maxHeight: 220, overflowY: "auto" }}>
        {candidates.map((c, i) => {
          const color = TYPE_COLORS[c.nodule_type] || "#f87171";
          return (
            <div key={i} style={{
              display: "grid",
              gridTemplateColumns: "20px 1fr auto",
              alignItems: "center",
              gap: "0.6rem",
              padding: "0.5rem 0.6rem",
              background: i === 0 ? "rgba(245,158,11,0.06)" : "var(--bg-secondary)",
              borderRadius: "var(--radius-sm)",
              border: i === 0 ? "1px solid rgba(245,158,11,0.2)" : "1px solid var(--border)",
              fontSize: "0.75rem",
            }}>
              <div style={{
                width: 18, height: 18, borderRadius: "50%",
                background: `${color}25`, border: `2px solid ${color}`,
                flexShrink: 0,
              }} />
              <div>
                <div style={{ display: "flex", gap: "0.4rem", alignItems: "center", marginBottom: "0.15rem" }}>
                  <span style={{ color: "var(--text-primary)", fontWeight: 500 }}>⌀ {c.diameter_mm}mm</span>
                  <span style={{ fontSize: "0.65rem", color, background: `${color}18`, padding: "0.1rem 0.4rem", borderRadius: 10 }}>{c.nodule_type}</span>
                </div>
                <div style={{ color: "var(--text-muted)", fontSize: "0.68rem" }}>
                  HU {c.mean_hu} · Circ {c.circularity?.toFixed(2)} · Solid {c.solidity?.toFixed(2)}
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.8rem", color: c.suspicion_score > 0.6 ? "var(--accent-red)" : c.suspicion_score > 0.4 ? "var(--accent-yellow)" : "var(--accent-green)" }}>
                  {(c.suspicion_score * 100).toFixed(0)}%
                </div>
                <div style={{ fontSize: "0.62rem", color: "var(--text-muted)" }}>suspicion</div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
