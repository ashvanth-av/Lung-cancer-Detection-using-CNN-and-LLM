import React from "react";

const inputStyle = {
  background: "var(--bg-secondary)",
  border: "1px solid var(--border)",
  borderRadius: "var(--radius-sm)",
  color: "var(--text-primary)",
  fontFamily: "var(--font-main)",
  fontSize: "0.82rem",
  padding: "0.45rem 0.75rem",
  outline: "none",
  width: "100%",
  transition: "border-color 0.2s",
};

function Field({ label, hint, children }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <label style={{ fontSize: "0.75rem", color: "var(--text-secondary)", fontWeight: 500 }}>{label}</label>
        {hint && <span style={{ fontSize: "0.62rem", color: "var(--text-muted)" }}>{hint}</span>}
      </div>
      {children}
    </div>
  );
}

export default function PatientForm({ context, onChange }) {
  const upd = (key, val) => onChange({ ...context, [key]: val });
  const focus = e => e.target.style.borderColor = "var(--accent-blue)";
  const blur  = e => e.target.style.borderColor = "var(--border)";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
      <div style={{ fontSize: "0.68rem", color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.07em" }}>
        Patient Context <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>(optional — improves Fleischner/Lung-RADS)</span>
      </div>

      {/* Age + Sex row */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.5rem" }}>
        <Field label="Age" hint="years">
          <input type="number" min="1" max="120"
            value={context.age || ""}
            onChange={e => upd("age", e.target.value)}
            placeholder="e.g. 62"
            style={inputStyle}
            onFocus={focus} onBlur={blur}
          />
        </Field>
        <Field label="Sex">
          <select
            value={context.sex || ""}
            onChange={e => upd("sex", e.target.value)}
            style={{ ...inputStyle, cursor: "pointer", color: context.sex ? "var(--text-primary)" : "var(--text-muted)" }}
            onFocus={focus} onBlur={blur}
          >
            <option value="">Not specified</option>
            <option value="Male">Male</option>
            <option value="Female">Female</option>
            <option value="Other">Other</option>
          </select>
        </Field>
      </div>

      {/* Smoking History */}
      <Field label="Smoking History" hint="Fleischner risk factor">
        <select
          value={context.smokingHistory || ""}
          onChange={e => upd("smokingHistory", e.target.value)}
          style={{ ...inputStyle, cursor: "pointer", color: context.smokingHistory ? "var(--text-primary)" : "var(--text-muted)" }}
          onFocus={focus} onBlur={blur}
        >
          <option value="">Not specified</option>
          <option value="Never smoker">Never smoker</option>
          <option value="Former smoker (<15 pack-years)">Former smoker (&lt;15 pack-years)</option>
          <option value="Former smoker (≥15 pack-years)">Former smoker (≥15 pack-years)</option>
          <option value="Current smoker (<1 pack/day)">Current smoker (&lt;1 pack/day)</option>
          <option value="Current smoker (≥1 pack/day)">Current smoker (≥1 pack/day)</option>
        </select>
      </Field>

      {/* Prior Imaging */}
      <Field label="Prior Imaging" hint="for comparison">
        <select
          value={context.prior_imaging || ""}
          onChange={e => upd("prior_imaging", e.target.value)}
          style={{ ...inputStyle, cursor: "pointer", color: context.prior_imaging ? "var(--text-primary)" : "var(--text-muted)" }}
          onFocus={focus} onBlur={blur}
        >
          <option value="">None provided</option>
          <option value="Prior CT — stable nodule">Prior CT — stable nodule</option>
          <option value="Prior CT — growing nodule">Prior CT — growing nodule</option>
          <option value="Prior CT — new nodule">Prior CT — new nodule</option>
          <option value="PET-CT available">PET-CT available</option>
          <option value="No prior imaging">No prior imaging</option>
        </select>
      </Field>

      {/* Symptoms */}
      <Field label="Reported Symptoms">
        <textarea
          value={context.symptoms || ""}
          onChange={e => upd("symptoms", e.target.value)}
          placeholder="e.g. chronic cough, hemoptysis, unexplained weight loss, dyspnea…"
          rows={2}
          style={{ ...inputStyle, resize: "none" }}
          onFocus={focus} onBlur={blur}
        />
      </Field>
    </div>
  );
}
