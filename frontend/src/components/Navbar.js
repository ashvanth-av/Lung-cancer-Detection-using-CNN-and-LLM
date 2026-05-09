import React, { useEffect, useState } from "react";
import { checkHealth } from "../utils/api";

export default function Navbar() {
  const [status, setStatus] = useState("checking");

  useEffect(() => {
    checkHealth()
      .then(() => setStatus("online"))
      .catch(() => setStatus("offline"));
  }, []);

  return (
    <nav style={{
      height: 56,
      background: "rgba(7,13,26,0.95)",
      backdropFilter: "blur(12px)",
      borderBottom: "1px solid var(--border)",
      display: "flex",
      alignItems: "center",
      padding: "0 1.5rem",
      gap: "1rem",
      position: "sticky",
      top: 0,
      zIndex: 100,
    }}>
      {/* Logo */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
        <div style={{
          width: 32, height: 32,
          borderRadius: "8px",
          background: "linear-gradient(135deg, #0ea5e9, #06b6d4)",
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: "1rem",
          boxShadow: "0 0 12px rgba(14,165,233,0.4)",
        }}>
          🫁
        </div>
        <div>
          <div style={{ fontWeight: 700, fontSize: "0.9rem", color: "var(--text-primary)", lineHeight: 1 }}>
            LungAI Detect
          </div>
          <div style={{ fontSize: "0.65rem", color: "var(--text-muted)", letterSpacing: "0.05em" }}>
            Clinical Decision Support
          </div>
        </div>
      </div>

      {/* Nav links */}
      <div style={{ display: "flex", gap: "0.25rem", marginLeft: "1.5rem" }}>
        {["Dashboard", "History", "Documentation"].map((link) => (
          <button
            key={link}
            style={{
              background: "transparent",
              border: "none",
              color: link === "Dashboard" ? "var(--accent-cyan)" : "var(--text-muted)",
              fontFamily: "var(--font-main)",
              fontSize: "0.83rem",
              fontWeight: link === "Dashboard" ? 500 : 400,
              padding: "0.35rem 0.75rem",
              borderRadius: "6px",
              cursor: "pointer",
              borderBottom: link === "Dashboard" ? "2px solid var(--accent-cyan)" : "none",
            }}
          >
            {link}
          </button>
        ))}
      </div>

      {/* Right side */}
      <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: "1rem" }}>
        {/* Model badge */}
        <div style={{
          display: "flex", alignItems: "center", gap: "0.4rem",
          padding: "0.3rem 0.75rem",
          background: "var(--bg-card)",
          border: "1px solid var(--border)",
          borderRadius: "20px",
          fontSize: "0.72rem",
          color: "var(--text-secondary)",
          fontFamily: "var(--font-mono)",
        }}>
          <span style={{ color: "var(--accent-cyan)" }}>EfficientNet-B3</span>
          <span style={{ color: "var(--text-muted)" }}>|</span>
          <span>97% Acc.</span>
        </div>

        {/* API status */}
        <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", fontSize: "0.75rem" }}>
          <div style={{
            width: 7, height: 7, borderRadius: "50%",
            background: status === "online" ? "var(--accent-green)" : status === "offline" ? "var(--accent-red)" : "var(--accent-yellow)",
            boxShadow: status === "online" ? "var(--glow-green)" : "none",
          }} />
          <span style={{ color: "var(--text-muted)" }}>
            {status === "online" ? "API Online" : status === "offline" ? "API Offline" : "Connecting..."}
          </span>
        </div>
      </div>
    </nav>
  );
}
