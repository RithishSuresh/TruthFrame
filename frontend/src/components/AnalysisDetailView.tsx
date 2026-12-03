import { useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  Download,
  Eye,
  FileCheck2,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";
import { getReportPdfUrl } from "../api/client";
import type { AnalysisResponse, SampledFrameInfo } from "../types/forensics";
import { TemporalQualityChart } from "./Charts";

type FrameViewMode = "original" | "gradcam" | "split";

function verdictBadgeClass(verdict: string): string {
  if (verdict === "REAL") return "badge-real";
  if (verdict === "FAKE") return "badge-fake";
  return "badge-inconclusive";
}

export function AnalysisDetailView({
  analysis,
  onReportDownloaded,
}: {
  analysis: AnalysisResponse;
  onReportDownloaded?: () => void;
}) {
  const [frameMode, setFrameMode] = useState<FrameViewMode>(
    analysis.explainability.available ? "split" : "original"
  );
  const [selectedFrame, setSelectedFrame] = useState<SampledFrameInfo | null>(
    null
  );
  const [copiedHash, setCopiedHash] = useState(false);

  const copySha256 = async () => {
    try {
      await navigator.clipboard.writeText(analysis.metadata.sha256_hash);
      setCopiedHash(true);
      setTimeout(() => setCopiedHash(false), 1800);
    } catch {
      // Clipboard API may be unavailable in restricted contexts
    }
  };

  const handleDownloadPdf = () => {
    const url = getReportPdfUrl(analysis.analysis_id);
    window.open(url, "_blank", "noopener,noreferrer");
    onReportDownloaded?.();
  };

  return (
    <div className="analysis-detail-stack">
      {/* Verdict + Reliability Summary */}
      <div className="detail-grid-2">
        <section className="panel-card verdict-panel">
          <div className="panel-header">
            <div>
              <span className="eyebrow">SCREENING VERDICT & UNCERTAINTY</span>
              <h3 className="filename-title">{analysis.filename}</h3>
            </div>
            <button
              type="button"
              className="btn-primary"
              onClick={handleDownloadPdf}
            >
              <Download size={16} />
              Download PDF Report
            </button>
          </div>

          <div className="verdict-banner">
            <div>
              <span className={`verdict-pill ${verdictBadgeClass(analysis.prediction)}`}>
                {analysis.prediction}
              </span>
              <p className="muted-caption">
                Raw binary leaning: <strong>{analysis.raw_prediction}</strong> |{" "}
                {analysis.uncertainty.uncertainty_level}
              </p>
            </div>
            <div className="confidence-callout">
              <span>Model Confidence</span>
              <strong>{analysis.confidence.toFixed(2)}%</strong>
            </div>
          </div>

          <div className="score-bars">
            <div className="score-bar-row">
              <div className="score-bar-label">
                <span>Real Score (1 − p)</span>
                <strong>{analysis.real_score.toFixed(2)}%</strong>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill real"
                  style={{ width: `${Math.min(100, analysis.real_score)}%` }}
                />
              </div>
            </div>
            <div className="score-bar-row">
              <div className="score-bar-label">
                <span>Fake Score (Sigmoid p)</span>
                <strong>{analysis.fake_score.toFixed(2)}%</strong>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill fake"
                  style={{ width: `${Math.min(100, analysis.fake_score)}%` }}
                />
              </div>
            </div>
          </div>

          <div className="uncertainty-box">
            <div className="uncertainty-row">
              <span>Experimental Calibrated Fake Score</span>
              <strong>
                {(analysis.uncertainty.calibrated_fake_probability * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="uncertainty-row">
              <span>Experimental Inconclusive Band</span>
              <strong>
                [{analysis.uncertainty.inconclusive_low.toFixed(2)},{" "}
                {analysis.uncertainty.inconclusive_high.toFixed(2)}]
              </strong>
            </div>
            <p className="interpretation-text">
              {analysis.uncertainty.interpretation}
            </p>
            <p className="muted-caption">
              {analysis.uncertainty.calibration_note}
            </p>
          </div>
        </section>

        {/* Forensic Evidence Ledger */}
        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">FORENSIC EVIDENCE LEDGER</span>
              <h3>Traceability & Technical Metadata</h3>
            </div>
            <span className="status-tag">
              <FileCheck2 size={14} />
              {analysis.ledger.report_status}
            </span>
          </div>

          <div className="ledger-hash-box">
            <div>
              <span className="muted-label">SHA-256 FILE DIGEST</span>
              <code className="mono-hash">{analysis.metadata.sha256_hash}</code>
            </div>
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={copySha256}
              title="Copy SHA-256 hash"
            >
              {copiedHash ? <Check size={14} /> : <Copy size={14} />}
              {copiedHash ? "Copied" : "Copy"}
            </button>
          </div>

          <div className="meta-grid">
            <div className="meta-item">
              <span>Analysis ID</span>
              <strong className="mono-inline">{analysis.analysis_id}</strong>
            </div>
            <div className="meta-item">
              <span>Report ID</span>
              <strong className="mono-inline">{analysis.report_id}</strong>
            </div>
            <div className="meta-item">
              <span>Analyzed At (UTC)</span>
              <strong>{analysis.analyzed_at}</strong>
            </div>
            <div className="meta-item">
              <span>Model Version</span>
              <strong>
                {analysis.ledger.model_name} v{analysis.ledger.model_version}
              </strong>
            </div>
            <div className="meta-item">
              <span>Resolution</span>
              <strong>{analysis.metadata.resolution}</strong>
            </div>
            <div className="meta-item">
              <span>Duration / FPS</span>
              <strong>
                {analysis.metadata.duration_seconds.toFixed(2)}s @{" "}
                {analysis.metadata.fps.toFixed(2)} FPS
              </strong>
            </div>
            <div className="meta-item">
              <span>Total Frames</span>
              <strong>{analysis.metadata.total_frames}</strong>
            </div>
            <div className="meta-item">
              <span>Container / Size</span>
              <strong>
                {analysis.metadata.container_format} ({analysis.metadata.file_size_mb.toFixed(2)} MB)
              </strong>
            </div>
          </div>

          <p className="muted-caption ledger-note">
            Sampled indices: [{analysis.metadata.sampled_frame_indices.join(", ")}]. A
            SHA-256 digest guarantees reproducible file traceability, not original media authenticity.
          </p>
        </section>
      </div>

      {/* Warnings & Limitations */}
      {(analysis.warnings.length > 0 || analysis.uncertainty.limitations.length > 0) && (
        <section className="panel-card warning-panel">
          <div className="warning-header">
            <AlertTriangle size={18} />
            <strong>Reliability Notice & Limitations</strong>
          </div>
          <ul className="limitation-list">
            {analysis.warnings.map((w, i) => (
              <li key={`w-${i}`} className="warn-highlight">
                {w}
              </li>
            ))}
            {analysis.uncertainty.limitations.map((lim, i) => (
              <li key={`l-${i}`}>{lim}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Temporal Video Quality Inspection */}
      <section className="panel-card">
        <div className="panel-header">
          <div>
            <span className="eyebrow">MODULE 3 — TEMPORAL INSPECTION</span>
            <h3>Video Quality & Temporal Signal Timeline</h3>
          </div>
          <span className="status-tag">
            Consistency: {analysis.temporal_quality.quality_consistency}
          </span>
        </div>

        <div className="quality-kpis">
          <div className="kpi-mini">
            <span>Readable Frames</span>
            <strong>
              {analysis.temporal_quality.readable_frames}/
              {analysis.temporal_quality.readable_frames +
                analysis.temporal_quality.unreadable_frames}
            </strong>
          </div>
          <div className="kpi-mini">
            <span>Mean Brightness</span>
            <strong>{analysis.temporal_quality.mean_brightness.toFixed(1)} / 255</strong>
          </div>
          <div className="kpi-mini">
            <span>Mean Sharpness</span>
            <strong>{analysis.temporal_quality.mean_sharpness.toFixed(1)}</strong>
          </div>
          <div className="kpi-mini">
            <span>Sharpness Var Ratio</span>
            <strong>{analysis.temporal_quality.sharpness_variation_ratio.toFixed(2)}</strong>
          </div>
        </div>

        <TemporalQualityChart frames={analysis.sampled_frames} />

        <div className="quality-observations">
          {analysis.temporal_quality.observations.map((obs, idx) => (
            <p key={idx}>• {obs}</p>
          ))}
          <p className="muted-caption">{analysis.temporal_quality.disclaimer}</p>
        </div>
      </section>

      {/* Sampled Frames + Grad-CAM Gallery */}
      <section className="panel-card">
        <div className="panel-header wrap-header">
          <div>
            <span className="eyebrow">VISUAL EVIDENCE & EXPLAINABLE AI</span>
            <h3>Chronological Sampled Frames ({analysis.sampled_frames.length})</h3>
            <p className="muted-caption">
              {analysis.explainability.explanation}
            </p>
          </div>
          <div className="segmented-control" role="group" aria-label="Frame display mode">
            <button
              type="button"
              className={frameMode === "original" ? "active" : ""}
              onClick={() => setFrameMode("original")}
            >
              Original
            </button>
            {analysis.explainability.available && (
              <>
                <button
                  type="button"
                  className={frameMode === "gradcam" ? "active" : ""}
                  onClick={() => setFrameMode("gradcam")}
                >
                  <Sparkles size={13} /> Grad-CAM
                </button>
                <button
                  type="button"
                  className={frameMode === "split" ? "active" : ""}
                  onClick={() => setFrameMode("split")}
                >
                  Side-by-Side
                </button>
              </>
            )}
          </div>
        </div>

        <div className="frames-grid-5">
          {analysis.sampled_frames.map((frame) => (
            <article key={frame.sequence_index} className="forensic-frame-card">
              {frameMode === "split" && frame.gradcam_image ? (
                <div className="split-frame-pair">
                  <img
                    src={frame.image}
                    alt={`Original frame ${frame.sequence_index}`}
                  />
                  <img
                    src={frame.gradcam_image}
                    alt={`Grad-CAM frame ${frame.sequence_index}`}
                  />
                </div>
              ) : (
                <img
                  src={
                    frameMode === "gradcam" && frame.gradcam_image
                      ? frame.gradcam_image
                      : frame.image
                  }
                  alt={`Sampled frame ${frame.sequence_index}`}
                  className="single-frame-img"
                />
              )}

              <div className="frame-card-body">
                <div className="frame-top-row">
                  <strong>
                    Frame {frame.sequence_index} (#{frame.frame_number})
                  </strong>
                  <span>{frame.timestamp.toFixed(2)}s</span>
                </div>
                <div className="frame-telemetry-row">
                  <span>{frame.quality.quality_label}</span>
                  <span>Lum {frame.quality.brightness_mean.toFixed(0)}</span>
                  <span>Sharp {frame.quality.sharpness_laplacian.toFixed(0)}</span>
                </div>
                {frame.gradcam_peak_region && (
                  <div className="gradcam-meta-row">
                    <span>Peak: {frame.gradcam_peak_region}</span>
                  </div>
                )}
                <button
                  type="button"
                  className="btn-ghost-sm full-width"
                  onClick={() => setSelectedFrame(frame)}
                >
                  <Eye size={13} /> Inspect Frame
                </button>
              </div>
            </article>
          ))}
        </div>

        <div className="explainability-caveats">
          <ShieldAlert size={16} />
          <div>
            <strong>Grad-CAM Scope & Limitations ({analysis.explainability.target_layer}):</strong>{" "}
            {analysis.explainability.limitations.join(" ")}
          </div>
        </div>
      </section>

      {/* Frame Zoom Modal */}
      {selectedFrame && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setSelectedFrame(null)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="panel-header">
              <div>
                <span className="eyebrow">FRAME TELEMETRY INSPECTOR</span>
                <h3>
                  Frame {selectedFrame.sequence_index} (#{selectedFrame.frame_number}) —{" "}
                  {selectedFrame.timestamp.toFixed(2)}s
                </h3>
              </div>
              <button
                type="button"
                className="btn-ghost-sm"
                onClick={() => setSelectedFrame(null)}
                aria-label="Close frame inspector"
              >
                <X size={16} />
              </button>
            </div>

            <div className="modal-images">
              <div>
                <p className="muted-label">ORIGINAL SAMPLED INPUT (224×224)</p>
                <img
                  src={selectedFrame.image}
                  alt={`Original frame ${selectedFrame.sequence_index}`}
                />
              </div>
              {selectedFrame.gradcam_image && (
                <div>
                  <p className="muted-label">
                    SEQUENCE GRAD-CAM ({selectedFrame.gradcam_peak_region})
                  </p>
                  <img
                    src={selectedFrame.gradcam_image}
                    alt={`Grad-CAM frame ${selectedFrame.sequence_index}`}
                  />
                </div>
              )}
            </div>

            <div className="meta-grid">
              <div className="meta-item">
                <span>Luminance</span>
                <strong>{selectedFrame.quality.brightness_mean.toFixed(2)} / 255</strong>
              </div>
              <div className="meta-item">
                <span>Contrast (Std Dev)</span>
                <strong>{selectedFrame.quality.contrast_std.toFixed(2)}</strong>
              </div>
              <div className="meta-item">
                <span>Sharpness (Laplacian)</span>
                <strong>
                  {selectedFrame.quality.sharpness_laplacian.toFixed(2)} (
                  {selectedFrame.quality.quality_label})
                </strong>
              </div>
              <div className="meta-item">
                <span>Grad-CAM Mean Intensity</span>
                <strong>
                  {selectedFrame.gradcam_intensity != null
                    ? selectedFrame.gradcam_intensity.toFixed(3)
                    : "N/A"}
                </strong>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
