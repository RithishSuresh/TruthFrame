import { useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, Info } from "lucide-react";
import type { EvaluationMetricsResponse } from "../types/forensics";
import { ProbabilityBandChart, RocCurveChart } from "./Charts";

export function EvaluationView({
  evaluation,
  loading,
  error,
}: {
  evaluation: EvaluationMetricsResponse | null;
  loading: boolean;
  error: string;
}) {
  const [activeSplit, setActiveSplit] = useState<"test" | "validation">("test");

  if (loading) {
    return (
      <div className="panel-card">
        <p className="muted-caption">Loading verified evaluation metrics...</p>
      </div>
    );
  }

  if (error || !evaluation) {
    return (
      <div className="panel-card warning-panel">
        <div className="warning-header">
          <AlertTriangle size={18} />
          <strong>Evaluation Metrics Unavailable</strong>
        </div>
        <p className="muted-caption">
          {error || "Run ml/evaluate_model.py to compute validation and test metrics."}
        </p>
      </div>
    );
  }

  const splitMetrics =
    activeSplit === "test"
      ? evaluation.test_metrics
      : evaluation.validation_metrics;
  const cm = splitMetrics.confusion_matrix;
  const cal = evaluation.calibration_and_thresholds;

  return (
    <div className="view-stack">
      <div className="panel-card warning-panel">
        <div className="warning-header">
          <AlertTriangle size={18} />
          <strong>Preliminary Benchmark Disclosure (16 Test Videos)</strong>
        </div>
        <p className="interpretation-text">
          The held-out test split contains only{" "}
          <strong>{evaluation.test_metrics.sample_count} videos</strong> (8 REAL, 8
          FAKE across 8 independent pairs). At the 0.50 threshold, the preserved
          CNN-LSTM model achieved{" "}
          <strong>{(evaluation.test_metrics.accuracy * 100).toFixed(1)}% accuracy</strong>{" "}
          (ROC-AUC {evaluation.test_metrics.roc_auc.toFixed(4)}). These results are
          strictly preliminary and reflect small-dataset generalization limits.
        </p>
      </div>

      <div className="section-toolbar">
        <div>
          <span className="eyebrow">MODULE 8 — GENUINE EVALUATION TELEMETRY</span>
          <h2>Model Performance & Calibration Diagnostics</h2>
        </div>
        <div className="segmented-control" role="group" aria-label="Evaluation split selector">
          <button
            type="button"
            className={activeSplit === "test" ? "active" : ""}
            onClick={() => setActiveSplit("test")}
          >
            Held-Out Test (n={evaluation.test_metrics.sample_count})
          </button>
          <button
            type="button"
            className={activeSplit === "validation" ? "active" : ""}
            onClick={() => setActiveSplit("validation")}
          >
            Validation (n={evaluation.validation_metrics.sample_count})
          </button>
        </div>
      </div>

      <div className="kpi-grid-5">
        <div className="kpi-card">
          <span>Accuracy (@ 0.50)</span>
          <strong>{(splitMetrics.accuracy * 100).toFixed(1)}%</strong>
          <small>n = {splitMetrics.sample_count} videos</small>
        </div>
        <div className="kpi-card">
          <span>Precision (FAKE)</span>
          <strong>{splitMetrics.precision.toFixed(2)}</strong>
          <small>Positive predictive value</small>
        </div>
        <div className="kpi-card">
          <span>Recall (FAKE)</span>
          <strong>{splitMetrics.recall.toFixed(2)}</strong>
          <small>Sensitivity</small>
        </div>
        <div className="kpi-card">
          <span>F1-Score</span>
          <strong>{splitMetrics.f1_score.toFixed(2)}</strong>
          <small>Harmonic mean</small>
        </div>
        <div className="kpi-card">
          <span>ROC-AUC</span>
          <strong>{splitMetrics.roc_auc.toFixed(4)}</strong>
          <small>Brier: {splitMetrics.brier_score.toFixed(4)}</small>
        </div>
      </div>

      <div className="detail-grid-2">
        {/* Confusion Matrix & Classification Report */}
        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">CLASSIFICATION BREAKDOWN</span>
              <h3>Confusion Matrix ({activeSplit.toUpperCase()})</h3>
            </div>
            <span className="status-tag">
              REAL {splitMetrics.class_distribution.REAL} / FAKE{" "}
              {splitMetrics.class_distribution.FAKE}
            </span>
          </div>

          <div className="cm-grid">
            <div className="cm-corner" />
            <div className="cm-col-head">Pred REAL</div>
            <div className="cm-col-head">Pred FAKE</div>

            <div className="cm-row-head">True REAL</div>
            <div className="cm-cell cm-tn">
              <strong>{cm.tn}</strong>
              <span>True Negative</span>
            </div>
            <div className="cm-cell cm-fp">
              <strong>{cm.fp}</strong>
              <span>False Positive</span>
            </div>

            <div className="cm-row-head">True FAKE</div>
            <div className="cm-cell cm-fn">
              <strong>{cm.fn}</strong>
              <span>False Negative</span>
            </div>
            <div className="cm-cell cm-tp">
              <strong>{cm.tp}</strong>
              <span>True Positive</span>
            </div>
          </div>

          <table className="data-table compact-table">
            <thead>
              <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Support</th>
              </tr>
            </thead>
            <tbody>
              {["REAL", "FAKE", "macro avg", "weighted avg"].map((cls) => {
                const row = splitMetrics.classification_report[cls];
                if (!row || typeof row === "number") return null;
                return (
                  <tr key={cls}>
                    <td>
                      <strong>{cls}</strong>
                    </td>
                    <td>{(row.precision ?? 0).toFixed(3)}</td>
                    <td>{(row.recall ?? 0).toFixed(3)}</td>
                    <td>{(row["f1-score"] ?? 0).toFixed(3)}</td>
                    <td>{row.support ?? 0}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>

        {/* ROC Curve & Probability Band */}
        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">DISCRIMINATION & UNCERTAINTY</span>
              <h3>ROC Curve & Probability Clustering</h3>
            </div>
            <BarChart3 size={18} className="accent-icon" />
          </div>

          <RocCurveChart metrics={splitMetrics} />
          <div className="spacer-sm" />
          <ProbabilityBandChart
            metrics={splitMetrics}
            low={cal.inconclusive_low}
            high={cal.inconclusive_high}
          />
          <p className="muted-caption">
            Probability range on {activeSplit}:{" "}
            {splitMetrics.probability_summary.min.toFixed(4)} –{" "}
            {splitMetrics.probability_summary.max.toFixed(4)} (mean{" "}
            {splitMetrics.probability_summary.mean.toFixed(4)}). Experimental
            band [{cal.inconclusive_low}, {cal.inconclusive_high}] flags{" "}
            {splitMetrics.inconclusive_band_analysis.inconclusive_count} of{" "}
            {splitMetrics.sample_count} videos as INCONCLUSIVE.
          </p>
        </section>
      </div>

      {/* Validation-only Calibration & Dataset Splits */}
      <div className="detail-grid-2">
        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">VALIDATION-ONLY TUNING (NEVER TEST)</span>
              <h3>Experimental Threshold & Platt Calibration Study</h3>
            </div>
          </div>
          <p className="muted-caption">{cal.experimental_notice}</p>
          <div className="spacer-sm" />
          <table className="data-table compact-table">
            <thead>
              <tr>
                <th>Threshold</th>
                <th>Val Acc</th>
                <th>Val Prec</th>
                <th>Val Recall</th>
                <th>Val F1</th>
              </tr>
            </thead>
            <tbody>
              {cal.threshold_sweep.map((row) => (
                <tr key={row.threshold}>
                  <td>{row.threshold.toFixed(2)}</td>
                  <td>{(row.accuracy * 100).toFixed(1)}%</td>
                  <td>{row.precision.toFixed(2)}</td>
                  <td>{row.recall.toFixed(2)}</td>
                  <td>{row.f1_score.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted-caption">
            Platt scaling (experimental, n=16 val): coef={cal.platt_scaling.coef},
            intercept={cal.platt_scaling.intercept} | Val Brier raw{" "}
            {cal.platt_scaling.validation_brier_raw} → calibrated{" "}
            {cal.platt_scaling.validation_brier_calibrated}.
          </p>
        </section>

        <section className="panel-card">
          <div className="panel-header">
            <div>
              <span className="eyebrow">PAIR-AWARE DATASET ARCHITECTURE</span>
              <h3>Dataset Splits & Training Context</h3>
            </div>
            <CheckCircle2 size={18} className="accent-icon" />
          </div>
          <table className="data-table compact-table">
            <thead>
              <tr>
                <th>Split</th>
                <th>Pairs</th>
                <th>Videos</th>
                <th>REAL</th>
                <th>FAKE</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(evaluation.dataset.splits).map(([name, info]) => (
                <tr key={name}>
                  <td>
                    <strong className="capitalize">{name}</strong>
                  </td>
                  <td>{info.pairs}</td>
                  <td>{info.videos}</td>
                  <td>{info.real}</td>
                  <td>{info.fake}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="info-callout">
            <Info size={16} />
            <span>{evaluation.model.training_history_note}</span>
          </div>
          <ul className="limitation-list">
            {evaluation.limitations.map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
