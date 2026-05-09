import React, { useState } from "react";

const TABS = ["Diagnostic", "Heatmap", "Overlay", "Original"];

function ZoneRow({ rank, region, maxScore }) {
  const pct = (region.score * 100).toFixed(1);
  const barWidth = maxScore > 0 ? (region.score / maxScore) * 100 : 0;
  const isTop = rank === 0;
  return (
    <div style={{
      display: "grid",
      gridTemplateColumns: "22px 1fr 60px 70px",
      alignItems: "center",
      gap: "0.5rem",
      padding: "0.4rem 0.6rem",
      background: isTop ? "rgba(139,92,246,0.08)" : "var(--bg-secondary)",
      borderRadius: "var(--radius-sm)",
      border: isTop ? "1px solid rgba(139,92,246,0.25)" : "1px solid var(--border)",
      fontSize: "0.75rem",
    }}>
      <div style={{
        width: 20, height: 20, borderRadius: "50%",
        background: `rgba(139,92,246,${0.9 - rank * 0.15})`,
        display: "flex", alignItems: "center", justifyContent: "center",
        fontSize: "0.62rem", fontWeight: 700, color: "white", flexShrink: 0,
      }}>{rank + 1}</div>
      <div>
        <div style={{ color: "var(--text-primary)", fontWeight: 500, lineHeight: 1.2 }}>
          {region.anatomical_label}
        </div>
        <div style={{ color: "var(--text-muted)", fontSize: "0.67rem", lineHeight: 1.3 }}>
          {region.anatomical_description?.substring(0, 50)}{region.anatomical_description?.length > 50 ? "…" : ""}
        </div>
      </div>
      <div style={{ fontFamily: "var(--font-mono)", color: "var(--accent-purple)", fontWeight: 600 }}>
        {pct}%
      </div>
      <div>
        <div className="progress-bar" style={{ height: 4 }}>
          <div style={{ height: "100%", width: `${barWidth}%`, background: "var(--accent-purple)", borderRadius: 2, transition: "width 0.8s ease" }} />
        </div>
      </div>
    </div>
  );
}

export default function SHAPPanel({ shapData }) {
  const [activeTab, setActiveTab] = useState(0);
  if (!shapData) return null;

  const images = [
    { label: "Diagnostic", src: `data:image/png;base64,${shapData.figure_b64}`, wide: true },
    { label: "Heatmap",    src: `data:image/png;base64,${shapData.heatmap_b64}`, wide: false },
    { label: "Overlay",    src: `data:image/png;base64,${shapData.overlay_b64}`, wide: false },
    { label: "Original",   src: `data:image/png;base64,${shapData.original_b64}`, wide: false },
  ];

  const maxScore = shapData.top_regions?.length ? Math.max(...shapData.top_regions.map(r => r.score)) : 1;

  return (
    <div className="card fade-in">
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginBottom: "0.75rem" }}>
        <div style={{
          width: 36, height: 36, borderRadius: 8,
          background: "rgba(139,92,246,0.12)", border: "1px solid rgba(139,92,246,0.3)",
          display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1rem",
        }}>🔬</div>
        <div>
          <div style={{ fontWeight: 600, color: "var(--text-primary)" }}>SHAP + GradCAM++ Explainability</div>
          <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>Fused pixel attribution with anatomical zone labeling</div>
        </div>
      </div>

      {/* Tab bar */}
      <div style={{ display: "flex", gap: "0.2rem", background: "var(--bg-secondary)", borderRadius: "var(--radius-sm)", padding: "0.2rem", marginBottom: "0.6rem" }}>
        {TABS.map((t, i) => (
          <button key={t} onClick={() => setActiveTab(i)} style={{
            flex: 1, padding: "0.35rem 0.4rem", borderRadius: 6,
            border: "none", cursor: "pointer",
            fontFamily: "var(--font-main)", fontSize: "0.72rem", fontWeight: 500,
            background: activeTab === i ? "var(--bg-card)" : "transparent",
            color: activeTab === i ? "var(--accent-cyan)" : "var(--text-muted)",
            boxShadow: activeTab === i ? "0 1px 4px rgba(0,0,0,0.3)" : "none",
            transition: "var(--transition)",
          }}>{t}</button>
        ))}
      </div>

      {/* Image */}
      <div style={{ borderRadius: "var(--radius-sm)", overflow: "hidden", background: "#000", border: "1px solid var(--border)", marginBottom: "0.6rem" }}>
        <img key={activeTab} src={images[activeTab].src} alt={images[activeTab].label}
          style={{ width: "100%", display: "block", objectFit: "contain", maxHeight: images[activeTab].wide ? 300 : 220 }} />
      </div>

      {/* Stats row */}
      <div style={{ display: "flex", gap: "0.4rem", marginBottom: "0.6rem" }}>
        {[
          ["Mean Attr.", `${(shapData.mean_importance*100).toFixed(1)}%`],
          ["Peak Attr.", `${(shapData.max_importance*100).toFixed(1)}%`],
          ["Top Zones",  shapData.top_regions?.length || 0],
        ].map(([k, v]) => (
          <div key={k} style={{ flex: 1, padding: "0.4rem", background: "var(--bg-secondary)", borderRadius: "var(--radius-sm)", border: "1px solid var(--border)", textAlign: "center" }}>
            <div style={{ fontSize: "0.62rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>{k}</div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: "0.88rem", color: "var(--accent-purple)", fontWeight: 600 }}>{v}</div>
          </div>
        ))}
      </div>

      {/* Anatomical regions */}
      {shapData.top_regions?.length > 0 && (
        <div>
          <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.06em", marginBottom: "0.4rem" }}>
            Top Anatomical Zones (SHAP Attribution)
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem" }}>
            {shapData.top_regions.slice(0, 4).map((r, i) => (
              <ZoneRow key={i} rank={i} region={r} maxScore={maxScore} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
