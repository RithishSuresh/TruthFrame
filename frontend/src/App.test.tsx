import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const mockEvaluation = {
  generated_at: "2026-12-03T10:00:00Z",
  model: {
    name: "TruthFrame_CNN_LSTM",
    version: "1.0.0",
    file: "models/truthframe_cnn_lstm.keras",
    architecture: "MobileNetV2 + LSTM(128)",
    total_params: 2979521,
    input_shape: [10, 224, 224, 3],
    training_history_available: false,
    training_history_note: "No training history saved.",
  },
  dataset: {
    total_videos: 106,
    readable_videos: 106,
    total_pairs: 53,
    pair_aware_splitting: true,
    splits: {
      train: { videos: 74, pairs: 37, real: 37, fake: 37 },
      validation: { videos: 16, pairs: 8, real: 8, fake: 8 },
      test: { videos: 16, pairs: 8, real: 8, fake: 8 },
    },
  },
  validation_metrics: {
    sample_count: 16,
    class_distribution: { REAL: 8, FAKE: 8 },
    threshold: 0.5,
    accuracy: 0.5,
    precision: 0.5,
    recall: 0.375,
    f1_score: 0.4286,
    roc_auc: 0.6094,
    brier_score: 0.2572,
    confusion_matrix: { labels: ["REAL", "FAKE"], matrix: [[5, 3], [5, 3]], tn: 5, fp: 3, fn: 5, tp: 3 },
    classification_report: {
      REAL: { precision: 0.5, recall: 0.625, "f1-score": 0.556, support: 8 },
      FAKE: { precision: 0.5, recall: 0.375, "f1-score": 0.429, support: 8 },
    },
    roc_curve: { fpr: [0, 1], tpr: [0, 1], thresholds: [1, 0] },
    inconclusive_band_analysis: { low: 0.42, high: 0.58, inconclusive_count: 4, decided_count: 12, decided_accuracy: 0.5833 },
    probability_summary: { min: 0.23, max: 0.67, mean: 0.46, std: 0.13 },
    samples: [{ index: 0, filename: "v11.mp4", pair_id: 11, true_label: "REAL", predicted_fake_prob: 0.47, predicted_class_at_050: "REAL", band_verdict: "INCONCLUSIVE" as const, correct_at_050: true }],
  },
  test_metrics: {
    sample_count: 16,
    class_distribution: { REAL: 8, FAKE: 8 },
    threshold: 0.5,
    accuracy: 0.5,
    precision: 0.5,
    recall: 0.5,
    f1_score: 0.5,
    roc_auc: 0.5469,
    brier_score: 0.26,
    confusion_matrix: { labels: ["REAL", "FAKE"], matrix: [[4, 4], [4, 4]], tn: 4, fp: 4, fn: 4, tp: 4 },
    classification_report: {
      REAL: { precision: 0.5, recall: 0.5, "f1-score": 0.5, support: 8 },
      FAKE: { precision: 0.5, recall: 0.5, "f1-score": 0.5, support: 8 },
    },
    roc_curve: { fpr: [0, 1], tpr: [0, 1], thresholds: [1, 0] },
    inconclusive_band_analysis: { low: 0.42, high: 0.58, inconclusive_count: 7, decided_count: 9, decided_accuracy: 0.4444 },
    probability_summary: { min: 0.31, max: 0.71, mean: 0.5, std: 0.11 },
    samples: [{ index: 0, filename: "v10.mp4", pair_id: 10, true_label: "REAL", predicted_fake_prob: 0.53, predicted_class_at_050: "FAKE", band_verdict: "INCONCLUSIVE" as const, correct_at_050: false }],
  },
  calibration_and_thresholds: {
    fitted_on_split: "validation",
    validation_sample_count: 16,
    experimental_notice: "Experimental only on 16 validation samples.",
    selected_decision_threshold: 0.5,
    inconclusive_low: 0.42,
    inconclusive_high: 0.58,
    threshold_sweep: [{ threshold: 0.5, accuracy: 0.5, precision: 0.5, recall: 0.38, f1_score: 0.43 }],
    platt_scaling: { coef: 1.0, intercept: 0.0, validation_brier_raw: 0.25, validation_brier_calibrated: 0.25 },
  },
  limitations: ["Test accuracy is 50% on 16 test videos."],
};

const mockAnalysisResponse = {
  analysis_id: "TF-ABC1234567",
  report_id: "RPT-20261203-XYZ",
  analyzed_at: "2026-12-03T10:05:00Z",
  filename: "demo.mp4",
  prediction: "FAKE" as const,
  raw_prediction: "FAKE" as const,
  fake_score: 76.4,
  real_score: 23.6,
  confidence: 76.4,
  message: "AI screening result only.",
  warnings: [],
  metadata: {
    filename: "demo.mp4",
    file_size_bytes: 512000,
    file_size_mb: 0.488,
    container_format: "MP4",
    sha256_hash: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    duration_seconds: 3.0,
    fps: 30.0,
    width: 1280,
    height: 720,
    resolution: "1280x720",
    total_frames: 90,
    sampled_frame_count: 10,
    sampled_frame_indices: [0, 10, 20, 30, 40, 50, 60, 70, 80, 89],
  },
  sampled_frames: Array.from({ length: 10 }, (_, idx) => ({
    sequence_index: idx + 1,
    frame_number: idx * 9,
    timestamp: idx * 0.3,
    image: "data:image/jpeg;base64,AAAA",
    gradcam_image: "data:image/jpeg;base64,BBBB",
    gradcam_peak_region: "Center",
    gradcam_intensity: 0.42,
    quality: {
      brightness_mean: 120,
      contrast_std: 30,
      sharpness_laplacian: 180,
      quality_label: "Sharp" as const,
      brightness_delta_prev: null,
      sharpness_delta_prev: null,
      readable: true,
    },
  })),
  temporal_quality: {
    readable_frames: 10,
    unreadable_frames: 0,
    mean_brightness: 120,
    brightness_std: 2,
    mean_sharpness: 180,
    min_sharpness: 170,
    max_sharpness: 190,
    sharpness_variation_ratio: 0.11,
    quality_consistency: "Consistent" as const,
    observations: ["All 10 sampled frames decoded cleanly."],
    disclaimer: "Technical quality metrics do not prove manipulation.",
  },
  uncertainty: {
    raw_fake_probability: 0.764,
    calibrated_fake_probability: 0.72,
    calibration_method: "Experimental Platt Scaling",
    calibration_note: "Experimental only.",
    decision_threshold: 0.5,
    inconclusive_low: 0.42,
    inconclusive_high: 0.58,
    is_inconclusive: false,
    margin_from_boundary: 0.264,
    uncertainty_level: "Lower Uncertainty" as const,
    interpretation: "Model leans FAKE outside the inconclusive zone.",
    limitations: ["Test accuracy is 50% on 16 test videos."],
  },
  explainability: {
    method: "Sequence-Aware Spatial-Temporal Grad-CAM",
    available: true,
    target_layer: "mobilenetv2_1.00_224/out_relu (7x7x1280)",
    spatial_grid: "7x7 upsampled to 224x224",
    explanation: "Heatmaps highlight spatial regions influencing the LSTM score.",
    limitations: ["Coarse 7x7 spatial resolution."],
  },
  ledger: {
    analysis_id: "TF-ABC1234567",
    report_id: "RPT-20261203-XYZ",
    analyzed_at: "2026-12-03T10:05:00Z",
    sha256_hash: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    model_name: "TruthFrame_CNN_LSTM",
    model_version: "1.0.0",
    model_architecture: "MobileNetV2 + LSTM(128)",
    sampled_indices: [0, 10, 20, 30, 40, 50, 60, 70, 80, 89],
    sampled_timestamps: [0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7],
    report_status: "Ready for PDF Export",
  },
};

describe("TruthFrame AI Dashboard", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/health")) {
          return new Response(
            JSON.stringify({
              status: "healthy",
              project: "TruthFrame AI",
              version: "2.0.0",
              model_loaded: true,
              database_ready: true,
              evaluation_loaded: true,
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/system")) {
          return new Response(
            JSON.stringify({
              project: "TruthFrame AI",
              version: "2.0.0",
              model_name: "TruthFrame_CNN_LSTM",
              model_version: "1.0.0",
              model_architecture: "MobileNetV2 + LSTM(128)",
              input_shape: [10, 224, 224, 3],
              num_frames: 10,
              max_file_size_mb: 100,
              allowed_extensions: [".avi", ".mkv", ".mov", ".mp4"],
              gradcam_supported: true,
              gradcam_target_layer: "mobilenetv2_1.00_224/out_relu",
              database_engine: "SQLite 3",
              dataset_summary: { total_videos: 106 },
              limitations: ["Preliminary prototype."],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/evaluation")) {
          return new Response(JSON.stringify(mockEvaluation), { status: 200 });
        }
        if (url.includes("/api/history") && (!init || init.method !== "DELETE")) {
          return new Response(
            JSON.stringify({
              items: [
                {
                  analysis_id: mockAnalysisResponse.analysis_id,
                  report_id: mockAnalysisResponse.report_id,
                  filename: mockAnalysisResponse.filename,
                  sha256_hash: mockAnalysisResponse.metadata.sha256_hash,
                  prediction: "FAKE",
                  raw_prediction: "FAKE",
                  real_score: 23.6,
                  fake_score: 76.4,
                  confidence: 76.4,
                  model_version: "1.0.0",
                  analyzed_at: "2026-12-03T10:05:00Z",
                  report_status: "Ready for PDF Export",
                  duration_seconds: 3.0,
                  resolution: "1280x720",
                  fps: 30.0,
                  file_size_bytes: 512000,
                },
              ],
              total: 1,
              stats: {
                total_analyses: 1,
                real_count: 0,
                fake_count: 1,
                inconclusive_count: 0,
                average_confidence: 76.4,
              },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/api/analyze")) {
          return new Response(JSON.stringify(mockAnalysisResponse), { status: 200 });
        }
        return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders dashboard overview and navigates to evaluation and history", async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(screen.getByText(/Explainable Deepfake Video Screening/i)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("CNN-LSTM Ready")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /^Model Evaluation$/i }));
    expect(screen.getByText(/Preliminary Benchmark Disclosure \(16 Test Videos\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /^Analysis History$/i }));
    await waitFor(() => {
      expect(screen.getByText("demo.mp4")).toBeInTheDocument();
    });
  });

  it("validates unsupported file extension and runs video upload analysis flow", async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);

    await user.click(screen.getByRole("button", { name: /^New Analysis$/i }));
    const fileInput = screen.getByLabelText("Select video file") as HTMLInputElement;

    const badFile = new File(["hello"], "bad.txt", { type: "text/plain" });
    await user.upload(fileInput, badFile);
    expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported video format/i);

    const goodFile = new File(["video-bytes"], "demo.mp4", { type: "video/mp4" });
    await user.upload(fileInput, goodFile);

    const analyzeBtn = screen.getByRole("button", { name: /Analyze Video/i });
    expect(analyzeBtn).toBeEnabled();
    await user.click(analyzeBtn);

    await waitFor(() => {
      expect(screen.getAllByText("76.40%").length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.getByText("TF-ABC1234567")).toBeInTheDocument();
    expect(screen.getByText(/Chronological Sampled Frames \(10\)/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Download PDF Report/i })).toBeInTheDocument();
  });

  it("displays backend error message when analysis request fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/analyze")) {
          return new Response(JSON.stringify({ detail: "Unable to open uploaded video." }), {
            status: 400,
          });
        }
        if (url.includes("/api/history")) {
          return new Response(
            JSON.stringify({
              items: [],
              total: 0,
              stats: { total_analyses: 0, real_count: 0, fake_count: 0, inconclusive_count: 0, average_confidence: 0 },
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({}), { status: 200 });
      })
    );

    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /^New Analysis$/i }));

    const fileInput = screen.getByLabelText("Select video file");
    const goodFile = new File(["corrupt"], "corrupt.mp4", { type: "video/mp4" });
    await user.upload(fileInput, goodFile);
    await user.click(screen.getByRole("button", { name: /Analyze Video/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Unable to open uploaded video/i);
    });
  });
});
