import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Download,
  FileSearch,
  FileText,
  History,
  LayoutDashboard,
  Menu,
  Search,
  ShieldCheck,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import {
  analyzeVideo,
  clearHistory,
  deleteHistoryItem,
  fetchEvaluation,
  fetchHealth,
  fetchHistory,
  fetchHistoryDetail,
  fetchSystemInfo,
  getReportPdfUrl,
} from "./api/client";
import { AnalysisDetailView } from "./components/AnalysisDetailView";
import { EvaluationView } from "./components/EvaluationView";
import { MethodologyView } from "./components/MethodologyView";
import { SystemInfoView } from "./components/SystemInfoView";
import type {
  AnalysisResponse,
  EvaluationMetricsResponse,
  HealthResponse,
  HistoryListItem,
  HistoryStats,
  SystemInfoResponse,
} from "./types/forensics";
import "./App.css";

type NavTab =
  | "overview"
  | "analyze"
  | "history"
  | "reports"
  | "evaluation"
  | "methodology"
  | "system";

const ALLOWED_EXTS = [".mp4", ".avi", ".mov", ".mkv"];
const MAX_BYTES = 100 * 1024 * 1024;

function validateVideoFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
  if (!hasAllowedExt) {
    return "Unsupported video format. Please select an MP4, AVI, MOV, or MKV file.";
  }
  if (file.size === 0) {
    return "Selected file is empty (0 bytes).";
  }
  if (file.size > MAX_BYTES) {
    return "Selected file exceeds the 100 MB upload limit.";
  }
  return null;
}

function verdictPillClass(verdict: string): string {
  if (verdict === "REAL") return "badge-real";
  if (verdict === "FAKE") return "badge-fake";
  return "badge-inconclusive";
}

function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [video, setVideo] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [currentResult, setCurrentResult] = useState<AnalysisResponse | null>(
    null
  );
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [analysisError, setAnalysisError] = useState("");

  const [historyItems, setHistoryItems] = useState<HistoryListItem[]>([]);
  const [historyStats, setHistoryStats] = useState<HistoryStats>({
    total_analyses: 0,
    real_count: 0,
    fake_count: 0,
    inconclusive_count: 0,
    average_confidence: 0,
  });
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [predictionFilter, setPredictionFilter] = useState("ALL");
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  const [selectedHistoryDetail, setSelectedHistoryDetail] =
    useState<AnalysisResponse | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null);
  const [evaluation, setEvaluation] =
    useState<EvaluationMetricsResponse | null>(null);
  const [evalLoading, setEvalLoading] = useState(true);
  const [evalError, setEvalError] = useState("");

  const loadHistory = useCallback(async (search = "", pred = "ALL") => {
    setHistoryLoading(true);
    setHistoryError("");
    try {
      const data = await fetchHistory(search, pred);
      setHistoryItems(data.items);
      setHistoryStats(data.stats);
    } catch (err) {
      setHistoryError(
        err instanceof Error ? err.message : "Unable to load analysis history."
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function initDiagnostics() {
      const [hRes, sRes, eRes] = await Promise.allSettled([
        fetchHealth(),
        fetchSystemInfo(),
        fetchEvaluation(),
      ]);
      if (!active) return;
      if (hRes.status === "fulfilled") setHealth(hRes.value);
      if (sRes.status === "fulfilled") setSystemInfo(sRes.value);
      if (eRes.status === "fulfilled") {
        setEvaluation(eRes.value);
      } else {
        setEvalError("Evaluation metrics could not be loaded from backend.");
      }
      setEvalLoading(false);
    }
    void initDiagnostics();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      void loadHistory(searchQuery, predictionFilter);
    }, 50);
    return () => clearTimeout(timer);
  }, [searchQuery, predictionFilter, loadHistory]);

  const handleFileSelected = (file: File | null) => {
    setCurrentResult(null);
    if (!file) {
      setVideo(null);
      setAnalysisError("");
      return;
    }
    const validationErr = validateVideoFile(file);
    if (validationErr) {
      setVideo(null);
      setAnalysisError(validationErr);
      return;
    }
    setVideo(file);
    setAnalysisError("");
  };

  const handleAnalyze = async () => {
    if (!video) {
      setAnalysisError("Please select a valid video file first.");
      return;
    }
    setLoadingAnalysis(true);
    setAnalysisError("");
    setCurrentResult(null);

    try {
      const result = await analyzeVideo(video);
      setCurrentResult(result);
      await loadHistory(searchQuery, predictionFilter);
    } catch (err) {
      setAnalysisError(
        err instanceof Error ? err.message : "Unable to analyze video."
      );
    } finally {
      setLoadingAnalysis(false);
    }
  };

  const handleInspectRecord = async (analysisId: string) => {
    setHistoryError("");
    try {
      const detail = await fetchHistoryDetail(analysisId);
      setSelectedHistoryDetail(detail);
      setActiveTab("history");
    } catch (err) {
      setHistoryError(
        err instanceof Error ? err.message : "Unable to load analysis detail."
      );
    }
  };

  const handleDeleteRecord = async (analysisId: string) => {
    try {
      await deleteHistoryItem(analysisId);
      if (selectedHistoryDetail?.analysis_id === analysisId) {
        setSelectedHistoryDetail(null);
      }
      await loadHistory(searchQuery, predictionFilter);
    } catch (err) {
      setHistoryError(
        err instanceof Error ? err.message : "Unable to delete record."
      );
    }
  };

  const handleClearAllHistory = async () => {
    try {
      await clearHistory();
      setConfirmClearOpen(false);
      setSelectedHistoryDetail(null);
      await loadHistory("", "ALL");
    } catch (err) {
      setHistoryError(
        err instanceof Error ? err.message : "Unable to clear history."
      );
    }
  };

  const navItems: Array<{
    id: NavTab;
    label: string;
    icon: typeof LayoutDashboard;
  }> = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "analyze", label: "New Analysis", icon: FileSearch },
    { id: "history", label: "Analysis History", icon: History },
    { id: "reports", label: "Forensic Reports", icon: FileText },
    { id: "evaluation", label: "Model Evaluation", icon: BarChart3 },
    { id: "methodology", label: "Methodology", icon: BookOpen },
    { id: "system", label: "System Info", icon: Cpu },
  ];

  const switchTab = (tab: NavTab) => {
    setActiveTab(tab);
    setMobileMenuOpen(false);
  };

  return (
    <div className="shell">
      {/* Sidebar Navigation */}
      <aside className={`sidebar ${mobileMenuOpen ? "open" : ""}`}>
        <div className="brand-block">
          <div className="brand-mark">
            <ShieldCheck size={20} />
          </div>
          <div>
            <h1 className="brand-title">
              TruthFrame <span>AI</span>
            </h1>
            <p className="brand-sub">Digital Video Forensics</p>
          </div>
          <button
            type="button"
            className="mobile-close-btn"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="nav-list" aria-label="Main navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${activeTab === item.id ? "active" : ""}`}
                onClick={() => switchTab(item.id)}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="health-chip">
            <span
              className={`status-dot ${
                health?.model_loaded ? "online" : "offline"
              }`}
            />
            <span>
              {health?.model_loaded ? "CNN-LSTM Ready" : "Backend Offline"}
            </span>
          </div>
          <p className="sidebar-caveat">
            Academic screening prototype. Preliminary 50% accuracy on 16 test videos.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="workspace">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <div>
              <span className="eyebrow">EXPLAINABLE TEMPORAL SCREENING PLATFORM</span>
              <h2 className="topbar-heading">
                {navItems.find((n) => n.id === activeTab)?.label}
              </h2>
            </div>
          </div>

          <div className="topbar-actions">
            <div className="topbar-pill">
              <Activity size={14} />
              <span>Model v1.0.0 · 10 Frames</span>
            </div>
            <button
              type="button"
              className="btn-primary"
              onClick={() => switchTab("analyze")}
            >
              <UploadCloud size={15} />
              Screen Video
            </button>
          </div>
        </header>

        <main className="main-content">
          {/* VIEW 1: OVERVIEW */}
          {activeTab === "overview" && (
            <div className="view-stack">
              <section className="hero-panel">
                <div>
                  <span className="eyebrow">FORENSIC EVIDENCE & TRACEABILITY ENGINE</span>
                  <h2>Explainable Deepfake Video Screening</h2>
                  <p className="hero-copy">
                    TruthFrame AI combines a MobileNetV2 + LSTM sequence classifier,
                    SHA-256 cryptographic file ledgering, temporal video quality inspection,
                    sequence-aware Grad-CAM heatmaps, and downloadable PDF forensic reports.
                  </p>
                  <div className="hero-cta-row">
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => switchTab("analyze")}
                    >
                      Start New Video Analysis
                    </button>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => switchTab("evaluation")}
                    >
                      Inspect Model Evaluation
                    </button>
                  </div>
                </div>
                <div className="hero-summary-card">
                  <span className="muted-label">BENCHMARK TRANSPARENCY</span>
                  <div className="hero-stat-row">
                    <span>Test Split Size</span>
                    <strong>{evaluation?.test_metrics?.sample_count ?? 16} Videos</strong>
                  </div>
                  <div className="hero-stat-row">
                    <span>Test Accuracy (@ 0.50)</span>
                    <strong>
                      {evaluation?.test_metrics
                        ? `${(evaluation.test_metrics.accuracy * 100).toFixed(1)}%`
                        : "50.0%"}
                    </strong>
                  </div>
                  <div className="hero-stat-row">
                    <span>Test ROC-AUC</span>
                    <strong>
                      {evaluation?.test_metrics
                        ? evaluation.test_metrics.roc_auc.toFixed(4)
                        : "0.5469"}
                    </strong>
                  </div>
                  <div className="hero-stat-row">
                    <span>Experimental Band</span>
                    <strong>[0.42, 0.58] INCONCLUSIVE</strong>
                  </div>
                </div>
              </section>

              <div className="kpi-grid-4">
                <div className="kpi-card">
                  <span>Total Screened Videos</span>
                  <strong>{historyStats.total_analyses}</strong>
                  <small>Persisted in SQLite ledger</small>
                </div>
                <div className="kpi-card">
                  <span>REAL / FAKE Split</span>
                  <strong>
                    {historyStats.real_count} / {historyStats.fake_count}
                  </strong>
                  <small>{historyStats.inconclusive_count} INCONCLUSIVE</small>
                </div>
                <div className="kpi-card">
                  <span>Avg Model Confidence</span>
                  <strong>{historyStats.average_confidence.toFixed(1)}%</strong>
                  <small>Score != verified accuracy</small>
                </div>
                <div className="kpi-card">
                  <span>Dataset Corpus</span>
                  <strong>106 Videos</strong>
                  <small>53 matched pairs (37/8/8 split)</small>
                </div>
              </div>

              <section className="panel-card">
                <div className="panel-header">
                  <div>
                    <span className="eyebrow">RECENT LEDGER ACTIVITY</span>
                    <h3>Latest Video Screenings</h3>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost-sm"
                    onClick={() => switchTab("history")}
                  >
                    View All History
                  </button>
                </div>

                {historyItems.length === 0 ? (
                  <p className="muted-caption">
                    No analyses persisted yet. Upload a video in New Analysis to create
                    the first traceable forensic record.
                  </p>
                ) : (
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Report ID</th>
                          <th>Filename</th>
                          <th>Verdict</th>
                          <th>Fake Score</th>
                          <th>Resolution</th>
                          <th>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {historyItems.slice(0, 5).map((item) => (
                          <tr key={item.analysis_id}>
                            <td className="mono-inline">{item.report_id}</td>
                            <td>{item.filename}</td>
                            <td>
                              <span
                                className={`verdict-pill sm ${verdictPillClass(
                                  item.prediction
                                )}`}
                              >
                                {item.prediction}
                              </span>
                            </td>
                            <td>{item.fake_score.toFixed(2)}%</td>
                            <td>{item.resolution}</td>
                            <td>
                              <button
                                type="button"
                                className="btn-ghost-sm"
                                onClick={() => handleInspectRecord(item.analysis_id)}
                              >
                                Inspect
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </div>
          )}

          {/* VIEW 2: NEW VIDEO ANALYSIS */}
          {activeTab === "analyze" && (
            <div className="view-stack">
              <section className="panel-card upload-panel">
                <div className="panel-header">
                  <div>
                    <span className="eyebrow">MODULE 2 — UPLOAD & SCREENING</span>
                    <h3>Analyze Video File</h3>
                    <p className="muted-caption">
                      Select an MP4, AVI, MOV, or MKV video (max 100 MB). Uploaded files are
                      hashed (SHA-256), sampled into 10 frames, inspected, and removed from temporary storage.
                    </p>
                  </div>
                </div>

                <label
                  className={`dropzone ${dragOver ? "drag-active" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    const dropped = e.dataTransfer.files?.[0] || null;
                    handleFileSelected(dropped);
                  }}
                >
                  <UploadCloud size={34} className="accent-icon" />
                  <strong>{video ? video.name : "Choose or drag a video file"}</strong>
                  <span>
                    {video
                      ? `${(video.size / (1024 * 1024)).toFixed(2)} MB · Ready for screening`
                      : "Supported formats: .mp4, .avi, .mov, .mkv (up to 100 MB)"}
                  </span>
                  <input
                    type="file"
                    accept=".mp4,.avi,.mov,.mkv"
                    aria-label="Select video file"
                    onChange={(e) =>
                      handleFileSelected(e.target.files?.[0] || null)
                    }
                  />
                </label>

                <div className="upload-actions">
                  <button
                    type="button"
                    className="btn-primary btn-lg"
                    onClick={handleAnalyze}
                    disabled={!video || loadingAnalysis}
                  >
                    {loadingAnalysis ? "Analyzing Video & Computing Grad-CAM..." : "Analyze Video"}
                  </button>
                  {video && !loadingAnalysis && (
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => handleFileSelected(null)}
                    >
                      Clear Selection
                    </button>
                  )}
                </div>

                {analysisError && (
                  <div className="error-banner" role="alert">
                    {analysisError}
                  </div>
                )}

                {loadingAnalysis && (
                  <div className="loading-banner" role="status">
                    Streaming upload, computing SHA-256 hash, extracting 10 frames,
                    evaluating quality metrics, and generating Grad-CAM overlays...
                  </div>
                )}
              </section>

              {currentResult && (
                <AnalysisDetailView
                  analysis={currentResult}
                  onReportDownloaded={() =>
                    loadHistory(searchQuery, predictionFilter)
                  }
                />
              )}
            </div>
          )}

          {/* VIEW 3: ANALYSIS HISTORY */}
          {activeTab === "history" && (
            <div className="view-stack">
              {selectedHistoryDetail && (
                <div className="detail-drawer-header">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => setSelectedHistoryDetail(null)}
                  >
                    ← Back to History Ledger
                  </button>
                </div>
              )}

              {selectedHistoryDetail ? (
                <AnalysisDetailView
                  analysis={selectedHistoryDetail}
                  onReportDownloaded={() =>
                    loadHistory(searchQuery, predictionFilter)
                  }
                />
              ) : (
                <section className="panel-card">
                  <div className="panel-header wrap-header">
                    <div>
                      <span className="eyebrow">MODULE 6 — PERSISTENT SQLITE LEDGER</span>
                      <h3>Analysis History ({historyItems.length})</h3>
                    </div>
                    <div className="history-controls">
                      <div className="search-box">
                        <Search size={15} />
                        <input
                          type="text"
                          placeholder="Search filename, SHA-256, or Report ID..."
                          value={searchQuery}
                          onChange={(e) => setSearchQuery(e.target.value)}
                          aria-label="Search analysis history"
                        />
                      </div>
                      <select
                        value={predictionFilter}
                        onChange={(e) => setPredictionFilter(e.target.value)}
                        aria-label="Filter by prediction"
                        className="select-input"
                      >
                        <option value="ALL">All Verdicts</option>
                        <option value="REAL">REAL</option>
                        <option value="FAKE">FAKE</option>
                        <option value="INCONCLUSIVE">INCONCLUSIVE</option>
                      </select>
                      {historyItems.length > 0 && (
                        <button
                          type="button"
                          className="btn-danger-outline"
                          onClick={() => setConfirmClearOpen(true)}
                        >
                          <Trash2 size={14} /> Clear History
                        </button>
                      )}
                    </div>
                  </div>

                  {historyError && (
                    <div className="error-banner" role="alert">
                      {historyError}
                    </div>
                  )}

                  {historyLoading ? (
                    <p className="muted-caption">Loading analysis history...</p>
                  ) : historyItems.length === 0 ? (
                    <p className="muted-caption">
                      No matching analysis records found.
                    </p>
                  ) : (
                    <div className="table-scroll">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Report ID</th>
                            <th>Filename</th>
                            <th>SHA-256 (Prefix)</th>
                            <th>Verdict</th>
                            <th>Real / Fake</th>
                            <th>Confidence</th>
                            <th>Analyzed At</th>
                            <th>Actions</th>
                          </tr>
                        </thead>
                        <tbody>
                          {historyItems.map((item) => (
                            <tr key={item.analysis_id}>
                              <td className="mono-inline">{item.report_id}</td>
                              <td>{item.filename}</td>
                              <td className="mono-inline" title={item.sha256_hash}>
                                {item.sha256_hash.slice(0, 14)}…
                              </td>
                              <td>
                                <span
                                  className={`verdict-pill sm ${verdictPillClass(
                                    item.prediction
                                  )}`}
                                >
                                  {item.prediction}
                                </span>
                              </td>
                              <td>
                                {item.real_score.toFixed(1)}% /{" "}
                                {item.fake_score.toFixed(1)}%
                              </td>
                              <td>{item.confidence.toFixed(2)}%</td>
                              <td>{item.analyzed_at}</td>
                              <td>
                                <div className="row-actions">
                                  <button
                                    type="button"
                                    className="btn-ghost-sm"
                                    onClick={() =>
                                      handleInspectRecord(item.analysis_id)
                                    }
                                  >
                                    Details
                                  </button>
                                  <a
                                    className="btn-ghost-sm"
                                    href={getReportPdfUrl(item.analysis_id)}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                  >
                                    PDF
                                  </a>
                                  <button
                                    type="button"
                                    className="btn-ghost-sm danger-text"
                                    onClick={() =>
                                      handleDeleteRecord(item.analysis_id)
                                    }
                                    aria-label={`Delete ${item.filename}`}
                                  >
                                    <Trash2 size={14} />
                                  </button>
                                </div>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              )}
            </div>
          )}

          {/* VIEW 4: FORENSIC REPORTS */}
          {activeTab === "reports" && (
            <div className="view-stack">
              <section className="panel-card">
                <div className="panel-header">
                  <div>
                    <span className="eyebrow">MODULE 7 — ACADEMIC & FORENSIC PDF EXPORT</span>
                    <h3>Forensic Report Center</h3>
                    <p className="muted-caption">
                      Generate downloadable PDF screening dossiers containing SHA-256 digests,
                      sampled frame grids, temporal quality metrics, Grad-CAM comparisons, and evaluation caveats.
                    </p>
                  </div>
                </div>

                {historyItems.length === 0 ? (
                  <p className="muted-caption">
                    No reports available yet. Analyze a video first to generate a forensic report.
                  </p>
                ) : (
                  <div className="reports-grid">
                    {historyItems.map((item) => (
                      <article key={item.analysis_id} className="report-card">
                        <div className="report-card-top">
                          <span className="mono-inline">{item.report_id}</span>
                          <span
                            className={`verdict-pill sm ${verdictPillClass(
                              item.prediction
                            )}`}
                          >
                            {item.prediction}
                          </span>
                        </div>
                        <h4>{item.filename}</h4>
                        <p className="muted-caption">
                          SHA-256: <code className="mono-inline">{item.sha256_hash.slice(0, 20)}…</code>
                        </p>
                        <div className="report-card-meta">
                          <span>Confidence: {item.confidence.toFixed(1)}%</span>
                          <span>{item.resolution} · {item.duration_seconds.toFixed(1)}s</span>
                          <span>Status: {item.report_status}</span>
                        </div>
                        <div className="row-actions">
                          <a
                            className="btn-primary"
                            href={getReportPdfUrl(item.analysis_id)}
                            target="_blank"
                            rel="noopener noreferrer"
                            onClick={() =>
                              setTimeout(
                                () => loadHistory(searchQuery, predictionFilter),
                                600
                              )
                            }
                          >
                            <Download size={14} /> Download PDF
                          </a>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() => handleInspectRecord(item.analysis_id)}
                          >
                            View Dossier
                          </button>
                        </div>
                      </article>
                    ))}
                  </div>
                )}
              </section>
            </div>
          )}

          {/* VIEW 5: MODEL EVALUATION */}
          {activeTab === "evaluation" && (
            <EvaluationView
              evaluation={evaluation}
              loading={evalLoading}
              error={evalError}
            />
          )}

          {/* VIEW 6: METHODOLOGY */}
          {activeTab === "methodology" && <MethodologyView />}

          {/* VIEW 7: SYSTEM INFO */}
          {activeTab === "system" && (
            <SystemInfoView health={health} systemInfo={systemInfo} />
          )}
        </main>
      </div>

      {/* Clear History Confirmation Modal */}
      {confirmClearOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setConfirmClearOpen(false)}
        >
          <div className="modal-card compact-modal" onClick={(e) => e.stopPropagation()}>
            <h3>Clear All Analysis History?</h3>
            <p className="muted-caption">
              This will permanently delete all {historyStats.total_analyses} screening
              records from the local SQLite database. This action cannot be undone.
            </p>
            <div className="row-actions end">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setConfirmClearOpen(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn-danger"
                onClick={handleClearAllHistory}
              >
                Confirm Clear All
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
