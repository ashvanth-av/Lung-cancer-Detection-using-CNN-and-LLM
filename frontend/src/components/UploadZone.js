import React, { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";

const ACCEPTED = {
  "image/png": [".png"],
  "image/jpeg": [".jpg", ".jpeg"],
  "application/dicom": [".dcm"],
  "application/octet-stream": [".dcm", ".npy"],
};

export default function UploadZone({ onFileSelected, disabled }) {
  const [preview, setPreview] = useState(null);

  const onDrop = useCallback(
    (accepted) => {
      if (!accepted.length) return;
      const file = accepted[0];
      if (file.type.startsWith("image/")) {
        const url = URL.createObjectURL(file);
        setPreview(url);
      } else {
        setPreview(null);
      }
      onFileSelected(file);
    },
    [onFileSelected]
  );

  const { getRootProps, getInputProps, isDragActive, isDragReject } = useDropzone({
    onDrop,
    accept: ACCEPTED,
    maxFiles: 1,
    disabled,
    maxSize: 50 * 1024 * 1024,
  });

  const borderColor = isDragReject
    ? "var(--accent-red)"
    : isDragActive
    ? "var(--accent-cyan)"
    : "var(--border-bright)";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
      <div
        {...getRootProps()}
        style={{
          border: `2px dashed ${borderColor}`,
          borderRadius: "var(--radius)",
          padding: "2rem",
          textAlign: "center",
          cursor: disabled ? "not-allowed" : "pointer",
          transition: "var(--transition)",
          background: isDragActive ? "rgba(6,182,212,0.05)" : "rgba(17,27,46,0.5)",
          opacity: disabled ? 0.6 : 1,
        }}
      >
        <input {...getInputProps()} />

        {/* Icon */}
        <div style={{ marginBottom: "0.75rem" }}>
          <svg width="48" height="48" viewBox="0 0 48 48" fill="none"
            style={{ margin: "0 auto", display: "block" }}>
            <rect width="48" height="48" rx="12"
              fill={isDragActive ? "rgba(6,182,212,0.15)" : "rgba(14,165,233,0.1)"} />
            <path d="M24 14 L24 30 M18 20 L24 14 L30 20"
              stroke={isDragActive ? "var(--accent-cyan)" : "var(--accent-blue)"}
              strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M14 34 L34 34" stroke="var(--text-muted)"
              strokeWidth="2" strokeLinecap="round" />
            <rect x="30" y="28" width="8" height="8" rx="4"
              fill="var(--accent-green)" />
          </svg>
        </div>

        {isDragActive ? (
          <p style={{ color: "var(--accent-cyan)", fontWeight: 600 }}>
            Drop CT scan here
          </p>
        ) : (
          <>
            <p style={{ color: "var(--text-primary)", fontWeight: 500, marginBottom: "0.4rem" }}>
              Drop CT scan or click to browse
            </p>
            <p style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>
              Supports DICOM (.dcm), PNG, JPG, NumPy (.npy)
            </p>
            <p style={{ color: "var(--text-muted)", fontSize: "0.75rem", marginTop: "0.25rem" }}>
              Max size: 50 MB
            </p>
          </>
        )}

        {isDragReject && (
          <p style={{ color: "var(--accent-red)", marginTop: "0.5rem", fontSize: "0.85rem" }}>
            ✗ Unsupported file format
          </p>
        )}
      </div>

      {/* Preview */}
      {preview && (
        <div style={{
          borderRadius: "var(--radius-sm)",
          overflow: "hidden",
          border: "1px solid var(--border)",
          position: "relative",
        }}>
          <img
            src={preview}
            alt="CT preview"
            style={{
              width: "100%",
              display: "block",
              maxHeight: "200px",
              objectFit: "contain",
              background: "#000",
            }}
          />
          <div style={{
            position: "absolute",
            bottom: 0, left: 0, right: 0,
            padding: "0.5rem",
            background: "linear-gradient(transparent, rgba(0,0,0,0.7))",
            fontSize: "0.75rem",
            color: "var(--text-secondary)",
            fontFamily: "var(--font-mono)",
          }}>
            Loaded
          </div>
        </div>
      )}
    </div>
  );
}
