import React, { useState, useRef, useEffect } from "react";
import { chatWithAssistant } from "../utils/api";
import ReactMarkdown from "react-markdown";

const QUICK_ACTIONS = [
  { label: "Differential Dx", q: "What are the top differential diagnoses for this nodule based on its HU value, morphology, and SHAP findings?" },
  { label: "Biopsy Criteria", q: "Does this nodule meet criteria for CT-guided biopsy or EBUS based on Lung-RADS and size?" },
  { label: "PET-CT Indication", q: "Is PET-CT indicated for this nodule, and what would we expect to see if malignant?" },
  { label: "Staging Workup", q: "What staging workup (TNM) would you recommend if this is confirmed malignant?" },
  { label: "Follow-up Plan",  q: "Give me the Fleischner 2017 follow-up CT schedule for this nodule based on size and patient risk." },
  { label: "Explain SHAP",    q: "Explain in radiological terms what the SHAP attribution in the RUL/hilar region means clinically." },
];

function Bubble({ msg }) {
  const isUser = msg.role === "user";
  return (
    <div className={isUser ? "chat-bubble-user" : "chat-bubble-ai"} style={{ fontSize: "0.82rem", lineHeight: 1.65 }}>
      {isUser ? (
        <span style={{ color: "var(--text-primary)" }}>{msg.content}</span>
      ) : (
        <div className="report-content" style={{ fontSize: "0.82rem" }}>
          <ReactMarkdown>{msg.content}</ReactMarkdown>
        </div>
      )}
    </div>
  );
}

export default function ChatAssistant({ prediction, shapInfo, patientContext, report, disabled }) {
  const [messages, setMessages] = useState([{
    role: "assistant",
    content: "**Clinical AI Consultant**\n\nI'm ready to assist with interpretation of this CT analysis. I can discuss:\n- Differential diagnosis & staging\n- Biopsy / PET-CT criteria\n- Fleischner / Lung-RADS follow-up protocols\n- SHAP anatomical zone interpretation\n\nUse the quick-action buttons below or ask any clinical question.",
  }]);
  const [input, setInput]   = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = async (text) => {
    const msg = (text || input).trim();
    if (!msg || loading || disabled) return;
    setMessages(prev => [...prev, { role: "user", content: msg }]);
    setInput("");
    setLoading(true);
    try {
      const history = messages.slice(1).map(m => ({ role: m.role, content: m.content }));
      const data = await chatWithAssistant(
        msg,
        prediction || {},
        shapInfo || {},
        history,
        patientContext || {},
        report || ""
      );
      setMessages(prev => [...prev, { role: "assistant", content: data.response }]);
    } catch {
      setMessages(prev => [...prev, { role: "assistant", content: "Connection error. Please check API configuration and try again." }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card fade-in" style={{ display: "flex", flexDirection: "column", height: 480 }}>
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginBottom: "0.6rem" }}>
        <div style={{
          width: 36, height: 36, borderRadius: "50%",
          background: "linear-gradient(135deg,var(--accent-blue),var(--accent-purple))",
          display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1rem",
          boxShadow: "var(--glow-blue)", flexShrink: 0,
        }}>🩺</div>
        <div style={{ flex: 1 }}>
          <div style={{ fontWeight: 600, fontSize: "0.88rem", color: "var(--text-primary)" }}>Doctor AI Consultant</div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.3rem" }}>
            <div style={{ width: 6, height: 6, borderRadius: "50%", background: disabled ? "var(--accent-yellow)" : "var(--accent-green)" }} />
            <span style={{ fontSize: "0.68rem", color: disabled ? "var(--accent-yellow)" : "var(--accent-green)" }}>
              {disabled ? "Upload CT scan to activate" : "Powered by Claude · Pulmonology specialist mode"}
            </span>
          </div>
        </div>
        <button
          className="btn btn-ghost"
          style={{ fontSize: "0.68rem", padding: "0.25rem 0.5rem" }}
          onClick={() => setMessages([{
            role: "assistant",
            content: "Conversation cleared. I'm ready for a new clinical consultation."
          }])}
        >
          Clear
        </button>
      </div>

      {/* Quick actions */}
      {!disabled && messages.length <= 2 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem", marginBottom: "0.5rem" }}>
          {QUICK_ACTIONS.map(({ label, q }) => (
            <button key={label} className="btn btn-ghost"
              onClick={() => send(q)}
              disabled={loading}
              style={{ fontSize: "0.68rem", padding: "0.25rem 0.55rem", borderRadius: "20px" }}>
              {label}
            </button>
          ))}
        </div>
      )}

      {/* Messages */}
      <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: "0.5rem", paddingRight: "0.25rem", marginBottom: "0.5rem" }}>
        {messages.map((m, i) => <Bubble key={i} msg={m} />)}
        {loading && (
          <div className="chat-bubble-ai" style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <div className="spinner" style={{ width: 13, height: 13 }} />
            <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>Consulting clinical knowledge base…</span>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div style={{ display: "flex", gap: "0.4rem" }}>
        <textarea
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
          disabled={disabled || loading}
          placeholder={disabled ? "Upload a CT scan to activate clinical consultation…" : "Ask about biopsy criteria, TNM staging, follow-up protocols, SHAP interpretation…"}
          rows={2}
          style={{
            flex: 1, background: "var(--bg-secondary)", border: "1px solid var(--border)",
            borderRadius: "var(--radius-sm)", color: "var(--text-primary)",
            fontFamily: "var(--font-main)", fontSize: "0.8rem",
            padding: "0.55rem 0.75rem", resize: "none", outline: "none",
            transition: "border-color 0.2s",
          }}
          onFocus={e => e.target.style.borderColor = "var(--accent-blue)"}
          onBlur={e => e.target.style.borderColor = "var(--border)"}
        />
        <button
          className="btn btn-primary"
          onClick={() => send()}
          disabled={disabled || loading || !input.trim()}
          style={{ alignSelf: "flex-end", padding: "0.6rem 0.9rem" }}
        >
          {loading ? <div className="spinner" style={{ width: 14, height: 14 }} /> : "→"}
        </button>
      </div>
    </div>
  );
}
