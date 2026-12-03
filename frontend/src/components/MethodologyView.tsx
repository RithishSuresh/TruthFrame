import { BookOpen, Cpu, Eye, GitBranch, Layers, ShieldAlert } from "lucide-react";

export function MethodologyView() {
  return (
    <div className="view-stack">
      <div className="section-toolbar">
        <div>
          <span className="eyebrow">ACADEMIC & FORENSIC METHODOLOGY</span>
          <h2>Architecture, Pipeline & Explainability Scope</h2>
        </div>
      </div>

      <div className="detail-grid-2">
        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">1. NEURAL ARCHITECTURE</span>
              <h3>MobileNetV2 + LSTM Sequence Classifier</h3>
            </div>
            <Cpu size={18} className="accent-icon" />
          </div>
          <ul className="limitation-list">
            <li>
              <strong>Input Tensor:</strong> 10 evenly spaced RGB frames per video, resized to{" "}
              <code>224 × 224 × 3</code> in <code>[0, 255]</code> range.
            </li>
            <li>
              <strong>Rescaling Layer:</strong> Built-in <code>Rescaling(1/127.5, offset=-1)</code>{" "}
              normalizes inputs to <code>[-1, 1]</code> for MobileNetV2.
            </li>
            <li>
              <strong>Spatial Backbone:</strong> Frozen ImageNet-pretrained{" "}
              <code>MobileNetV2</code> inside <code>TimeDistributed</code> +{" "}
              <code>GlobalAveragePooling2D</code> (1,280-D vector per frame; 2,257,984 non-trainable params).
            </li>
            <li>
              <strong>Temporal Head:</strong> <code>LSTM(128)</code> + <code>Dropout(0.4)</code> +{" "}
              <code>Dense(1, sigmoid)</code> (721,537 trainable params). Output represents the{" "}
              <strong>FAKE</strong> probability score.
            </li>
          </ul>
        </section>

        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">2. PAIR-AWARE SPLITTING</span>
              <h3>Leakage-Free Dataset Partitioning</h3>
            </div>
            <GitBranch size={18} className="accent-icon" />
          </div>
          <ul className="limitation-list">
            <li>
              <strong>Dataset Size:</strong> 106 readable videos organized as 53 matched REAL/FAKE pairs
              (<code>v1..v53</code> and <code>vs1..vs53</code>).
            </li>
            <li>
              <strong>Pair Grouping:</strong> Real and fake counterparts of the same subject/source are
              assigned a shared <code>pair_id</code> so related videos never leak across splits.
            </li>
            <li>
              <strong>Split Ratio:</strong> 37 pairs (74 videos) Training, 8 pairs (16 videos) Validation,
              and 8 pairs (16 videos) Held-out Test.
            </li>
            <li>
              <strong>Small-Sample Caveat:</strong> With 37 training pairs and 16 test videos, metrics are
              preliminary and cannot support claims of reliable real-world deepfake detection.
            </li>
          </ul>
        </section>

        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">3. EXPLAINABLE AI (GRAD-CAM)</span>
              <h3>Sequence-Aware Spatial-Temporal Grad-CAM</h3>
            </div>
            <Eye size={18} className="accent-icon" />
          </div>
          <ul className="limitation-list">
            <li>
              <strong>Technical Validity:</strong> Verified via TensorFlow{" "}
              <code>GradientTape</code> from the pre-sigmoid dense logit through <code>LSTM(128)</code>{" "}
              and <code>GlobalAveragePooling2D</code> back to{" "}
              <code>mobilenetv2_1.00_224/out_relu</code> (<code>7×7×1280</code>).
            </li>
            <li>
              <strong>What It Shows:</strong> Coarse spatial regions in each sampled frame that pushed the
              sequence-level LSTM score toward its leaning class.
            </li>
            <li>
              <strong>Explicit Limitations:</strong> Coarse <code>7×7</code> resolution upsampled to{" "}
              <code>224×224</code>, frozen ImageNet filters, and sequence-coupled gradients (not
              single-frame authenticity or pixel-level tampering proof).
            </li>
          </ul>
        </section>

        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">4. FORENSIC TRACEABILITY</span>
              <h3>Evidence Ledger & Uncertainty Band</h3>
            </div>
            <Layers size={18} className="accent-icon" />
          </div>
          <ul className="limitation-list">
            <li>
              <strong>Forensic Evidence Ledger:</strong> Every screening generates a unique Analysis ID,
              Report ID, UTC timestamp, video SHA-256 hash, technical metadata, and sampled frame indices
              persisted in SQLite.
            </li>
            <li>
              <strong>Temporary Video Handling:</strong> Uploaded videos are streamed to temporary storage
              for frame sampling and deleted immediately after analysis.
            </li>
            <li>
              <strong>Experimental Uncertainty Band:</strong> Scores inside <code>[0.42, 0.58]</code> are
              surfaced as <strong>INCONCLUSIVE</strong> (fitted strictly on 16 validation videos and marked
              experimental).
            </li>
          </ul>
        </section>
      </div>

      <section className="panel-card warning-panel">
        <div className="warning-header">
          <ShieldAlert size={18} />
          <strong>Core Scientific Integrity Principles</strong>
        </div>
        <p className="interpretation-text">
          <BookOpen size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
          TruthFrame AI distinguishes <strong>technical video quality observations</strong> (blur,
          brightness, contrast), <strong>model output probabilities</strong>, and{" "}
          <strong>cryptographic file traceability</strong> (SHA-256). None of these artifacts independently
          proves whether a video is genuine or fabricated.
        </p>
      </section>
    </div>
  );
}
