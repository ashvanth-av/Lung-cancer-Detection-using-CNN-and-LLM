import React, { useState } from "react";
import ReactMarkdown from "react-markdown";

function LungRadsExtractor({ report }) {
  if (!report) return null;
  const match = report.match(/Lung-RADS[^:]*:\s*Category\s*([0-9X]+[AB]?)/i)
             || report.match(/Category\s+([0-9]+[AB]?)/i);
  if (!match) return null;
  const cat = match[1];
  const color = ["4B","4X"].includes(cat) ? "#ef4444"
              : cat === "4A" ? "#f59e0b"
              : cat === "3"  ? "#06b6d4"
              : "#10b981";
  return (
    <div style={{
      display: "inline-flex", alignItems: "center", gap: "0.4rem",
      padding: "0.25rem 0.75rem", borderRadius: "20px",
      background: `${color}18`, border: `1px solid ${color}40`,
      fontSize: "0.75rem", fontWeight: 600, color,
      marginBottom: "0.75rem",
    }}>
      <span>Lung-RADS</span>
      <span style={{ fontFamily: "var(--font-mono)", fontSize: "0.9rem" }}>Cat. {cat}</span>
    </div>
  );
}

export default function ClinicalReport({ report, isLoading }) {
  const [copied, setCopied] = useState(false);
  const [view, setView] = useState("formatted"); // "formatted" | "raw"

  const handleCopy = () => {
    navigator.clipboard.writeText(report);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="card fade-in" style={{ display: "flex", flexDirection: "column" }}>
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginBottom: "0.75rem" }}>
        <div style={{
          width: 36, height: 36, borderRadius: 8,
          background: "rgba(6,182,212,0.12)", border: "1px solid rgba(6,182,212,0.3)",
          display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1rem",
        }}>📋</div>
        <div style={{ flex: 1 }}>
          <div style={{ fontWeight: 600, color: "var(--text-primary)" }}>Radiology Report</div>
          <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>Fleischner 2017 · Lung-RADS 2022 · Claude LLM</div>
        </div>
        {report && (
          <div style={{ display: "flex", gap: "0.3rem" }}>
            <button className="btn btn-ghost" onClick={() => setView(v => v === "formatted" ? "raw" : "formatted")}
              style={{ fontSize: "0.7rem", padding: "0.3rem 0.6rem" }}>
              {view === "formatted" ? "Raw" : "Formatted"}
            </button>
            <button className="btn btn-ghost" onClick={handleCopy}
              style={{ fontSize: "0.7rem", padding: "0.3rem 0.6rem" }}>
              {copied ? "✓ Copied" : "Copy"}
            </button>
          </div>
        )}
      </div>

      {/* Lung-RADS badge */}
      {report && <LungRadsExtractor report={report} />}

      {/* Body */}
      {isLoading ? (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
          {[100,80,90,60,85,70,55,88].map((w,i) => (
            <div key={i} className="skeleton" style={{ height: 13, width: `${w}%` }} />
          ))}
          <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", marginTop: "0.3rem", color: "var(--text-muted)", fontSize: "0.78rem" }}>
            <div className="spinner" style={{ width: 13, height: 13 }} />
            Generating structured radiology report…
          </div>
        </div>
      ) : report ? (
        <div style={{ flex: 1, overflowY: "auto", maxHeight: 420, paddingRight: "0.25rem" }}>
          {view === "formatted" ? (
            <div className="report-content">
              <ReactMarkdown>{report}</ReactMarkdown>
            </div>
          ) : (
            <pre style={{
              fontFamily: "var(--font-mono)", fontSize: "0.72rem",
              color: "var(--text-secondary)", whiteSpace: "pre-wrap",
              background: "var(--bg-secondary)", padding: "0.75rem",
              borderRadius: "var(--radius-sm)", border: "1px solid var(--border)",
            }}>
              {report}
            </pre>
          )}
        </div>
      ) : (
        <div style={{ textAlign: "center", padding: "2rem", color: "var(--text-muted)" }}>
          <div style={{ fontSize: "2.5rem", marginBottom: "0.5rem" }}>📄</div>
          <div>Structured radiology report will appear after analysis</div>
          <div style={{ fontSize: "0.72rem", marginTop: "0.4rem", color: "var(--text-muted)" }}>
            Includes Lung-RADS category, Fleischner recommendations, differential diagnosis
          </div>
        </div>
      )}

      {/* Disclaimer */}
      {report && (
        <div style={{
          marginTop: "0.75rem", padding: "0.5rem 0.75rem",
          background: "rgba(245,158,11,0.07)", border: "1px solid rgba(245,158,11,0.18)",
          borderRadius: "var(--radius-sm)", fontSize: "0.68rem", color: "var(--accent-yellow)",
          display: "flex", gap: "0.35rem",
        }}>
          <span>⚠</span>
          <span>AI-generated decision support only. Must be reviewed by a qualified radiologist. Not a clinical diagnosis.</span>
        </div>
      )}
    </div>
  );
}
