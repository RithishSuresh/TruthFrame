import { Database, HardDrive, Server, ShieldCheck } from "lucide-react";
import type { HealthResponse, SystemInfoResponse } from "../types/forensics";

export function SystemInfoView({
  health,
  systemInfo,
}: {
  health: HealthResponse | null;
  systemInfo: SystemInfoResponse | null;
}) {
  return (
    <div className="view-stack">
      <div className="section-toolbar">
        <div>
          <span className="eyebrow">ENVIRONMENT & RUNTIME SPECIFICATION</span>
          <h2>System Information & Diagnostics</h2>
        </div>
      </div>

      <div className="kpi-grid-4">
        <div className="kpi-card">
          <span>Backend Service</span>
          <strong className={health?.status === "healthy" ? "text-real" : "text-warn"}>
            {health ? health.status.toUpperCase() : "OFFLINE"}
          </strong>
          <small>API v{health?.version ?? "2.0.0"}</small>
        </div>
        <div className="kpi-card">
          <span>CNN-LSTM Model</span>
          <strong className={health?.model_loaded ? "text-real" : "text-fake"}>
            {health?.model_loaded ? "LOADED" : "UNAVAILABLE"}
          </strong>
          <small>{systemInfo?.model_name ?? "TruthFrame_CNN_LSTM"}</small>
        </div>
        <div className="kpi-card">
          <span>SQLite Ledger</span>
          <strong className={health?.database_ready ? "text-real" : "text-warn"}>
            {health?.database_ready ? "READY" : "INITIALIZING"}
          </strong>
          <small>{systemInfo?.database_engine ?? "SQLite 3"}</small>
        </div>
        <div className="kpi-card">
          <span>Grad-CAM Engine</span>
          <strong className={systemInfo?.gradcam_supported ? "text-real" : "text-warn"}>
            {systemInfo?.gradcam_supported ? "ACTIVE" : "DISABLED"}
          </strong>
          <small>out_relu (7×7×1280)</small>
        </div>
      </div>

      <div className="detail-grid-2">
        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">MODEL & INFERENCE PARAMETERS</span>
              <h3>Runtime Configuration</h3>
            </div>
            <Server size={18} className="accent-icon" />
          </div>
          <div className="meta-grid">
            <div className="meta-item">
              <span>Model Version</span>
              <strong>{systemInfo?.model_version ?? "1.0.0"}</strong>
            </div>
            <div className="meta-item">
              <span>Input Tensor Shape</span>
              <strong>
                [{systemInfo?.input_shape.join(" × ") ?? "10 × 224 × 224 × 3"}]
              </strong>
            </div>
            <div className="meta-item">
              <span>Max Upload Size</span>
              <strong>{systemInfo?.max_file_size_mb ?? 100} MB</strong>
            </div>
            <div className="meta-item">
              <span>Supported Formats</span>
              <strong>
                {systemInfo?.allowed_extensions.join(", ") ?? ".mp4, .avi, .mov, .mkv"}
              </strong>
            </div>
            <div className="meta-item wide-meta">
              <span>Architecture</span>
              <strong>
                {systemInfo?.model_architecture ??
                  "MobileNetV2 (ImageNet frozen) + LSTM(128) + Dense(1, sigmoid)"}
              </strong>
            </div>
            <div className="meta-item wide-meta">
              <span>Grad-CAM Target Layer</span>
              <strong className="mono-inline">
                {systemInfo?.gradcam_target_layer ??
                  "mobilenetv2_1.00_224/out_relu (7x7x1280)"}
              </strong>
            </div>
          </div>
        </section>

        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">SECURITY & STORAGE HYGIENE</span>
              <h3>Forensic Data Governance</h3>
            </div>
            <ShieldCheck size={18} className="accent-icon" />
          </div>
          <ul className="limitation-list">
            <li>
              <HardDrive size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
              Uploaded videos are streamed to isolated temporary files for frame sampling and deleted
              immediately in a <code>finally</code> block.
            </li>
            <li>
              <Database size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
              SQLite stores only forensic ledger metadata, quality telemetry, sampled frame thumbnails,
              and Grad-CAM overlays—never raw video binaries.
            </li>
            <li>
              Extension validation, empty-file rejection, 100 MB streaming cap, and sanitized HTTP
              exception handlers protect backend stability.
            </li>
          </ul>
          {systemInfo?.limitations && (
            <div className="spacer-sm">
              <span className="muted-label">SYSTEM LIMITATIONS</span>
              <ul className="limitation-list">
                {systemInfo.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
