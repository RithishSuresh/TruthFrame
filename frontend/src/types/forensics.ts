export type VerdictType = "REAL" | "FAKE" | "INCONCLUSIVE";

export interface VideoMetadata {
  filename: string;
  file_size_bytes: number;
  file_size_mb: number;
  container_format: string;
  sha256_hash: string;
  duration_seconds: number;
  fps: number;
  width: number;
  height: number;
  resolution: string;
  total_frames: number;
  sampled_frame_count: number;
  sampled_frame_indices: number[];
}

export interface FrameQualityMetrics {
  brightness_mean: number;
  contrast_std: number;
  sharpness_laplacian: number;
  quality_label: "Sharp" | "Moderate" | "Soft / Blurry";
  brightness_delta_prev: number | null;
  sharpness_delta_prev: number | null;
  readable: boolean;
}

export interface SampledFrameInfo {
  sequence_index: number;
  frame_number: number;
  timestamp: number;
  image: string;
  gradcam_image?: string | null;
  gradcam_peak_region?: string | null;
  gradcam_intensity?: number | null;
  quality: FrameQualityMetrics;
}

export interface TemporalQualitySummary {
  readable_frames: number;
  unreadable_frames: number;
  mean_brightness: number;
  brightness_std: number;
  mean_sharpness: number;
  min_sharpness: number;
  max_sharpness: number;
  sharpness_variation_ratio: number;
  quality_consistency: "Consistent" | "Moderate Variation" | "High Variation";
  observations: string[];
  disclaimer: string;
}

export interface UncertaintyInfo {
  raw_fake_probability: number;
  calibrated_fake_probability: number;
  calibration_method: string;
  calibration_note: string;
  decision_threshold: number;
  inconclusive_low: number;
  inconclusive_high: number;
  is_inconclusive: boolean;
  margin_from_boundary: number;
  uncertainty_level: "High Uncertainty" | "Moderate Uncertainty" | "Lower Uncertainty";
  interpretation: string;
  limitations: string[];
}

export interface ExplainabilitySummary {
  method: string;
  available: boolean;
  target_layer: string;
  spatial_grid: string;
  explanation: string;
  limitations: string[];
}

export interface ForensicLedger {
  analysis_id: string;
  report_id: string;
  analyzed_at: string;
  sha256_hash: string;
  model_name: string;
  model_version: string;
  model_architecture: string;
  sampled_indices: number[];
  sampled_timestamps: number[];
  report_status: string;
}

export interface AnalysisResponse {
  analysis_id: string;
  report_id: string;
  analyzed_at: string;
  filename: string;
  prediction: VerdictType;
  raw_prediction: "REAL" | "FAKE";
  fake_score: number;
  real_score: number;
  confidence: number;
  message: string;
  warnings: string[];
  metadata: VideoMetadata;
  sampled_frames: SampledFrameInfo[];
  temporal_quality: TemporalQualitySummary;
  uncertainty: UncertaintyInfo;
  explainability: ExplainabilitySummary;
  ledger: ForensicLedger;
}

export interface HistoryListItem {
  analysis_id: string;
  report_id: string;
  filename: string;
  sha256_hash: string;
  prediction: VerdictType;
  raw_prediction: "REAL" | "FAKE";
  real_score: number;
  fake_score: number;
  confidence: number;
  model_version: string;
  analyzed_at: string;
  report_status: string;
  duration_seconds: number;
  resolution: string;
  fps: number;
  file_size_bytes: number;
}

export interface HistoryStats {
  total_analyses: number;
  real_count: number;
  fake_count: number;
  inconclusive_count: number;
  average_confidence: number;
}

export interface HistoryListResponse {
  items: HistoryListItem[];
  total: number;
  stats: HistoryStats;
}

export interface HealthResponse {
  status: string;
  project: string;
  version: string;
  model_loaded: boolean;
  database_ready: boolean;
  evaluation_loaded: boolean;
}

export interface SystemInfoResponse {
  project: string;
  version: string;
  model_name: string;
  model_version: string;
  model_architecture: string;
  input_shape: number[];
  num_frames: number;
  max_file_size_mb: number;
  allowed_extensions: string[];
  gradcam_supported: boolean;
  gradcam_target_layer: string;
  database_engine: string;
  dataset_summary: Record<string, unknown>;
  limitations: string[];
}

export interface SplitMetrics {
  sample_count: number;
  class_distribution: Record<string, number>;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  brier_score: number;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  classification_report: Record<
    string,
    { precision?: number; recall?: number; "f1-score"?: number; support?: number } | number
  >;
  roc_curve: {
    fpr: number[];
    tpr: number[];
    thresholds: number[];
  };
  inconclusive_band_analysis: {
    low: number;
    high: number;
    inconclusive_count: number;
    decided_count: number;
    decided_accuracy: number | null;
  };
  probability_summary: {
    min: number;
    max: number;
    mean: number;
    std: number;
  };
  samples: Array<{
    index: number;
    filename: string;
    pair_id: number | null;
    true_label: string;
    predicted_fake_prob: number;
    predicted_class_at_050: string;
    band_verdict: VerdictType;
    correct_at_050: boolean;
  }>;
}

export interface EvaluationMetricsResponse {
  generated_at: string;
  model: {
    name: string;
    version: string;
    file: string;
    architecture: string;
    total_params: number;
    input_shape: number[];
    training_history_available: boolean;
    training_history_note: string;
  };
  dataset: {
    total_videos: number;
    readable_videos: number;
    total_pairs: number;
    pair_aware_splitting: boolean;
    splits: Record<
      string,
      { videos: number; pairs: number; real: number; fake: number }
    >;
  };
  validation_metrics: SplitMetrics;
  test_metrics: SplitMetrics;
  calibration_and_thresholds: {
    fitted_on_split: string;
    validation_sample_count: number;
    experimental_notice: string;
    selected_decision_threshold: number;
    inconclusive_low: number;
    inconclusive_high: number;
    threshold_sweep: Array<{
      threshold: number;
      accuracy: number;
      precision: number;
      recall: number;
      f1_score: number;
    }>;
    platt_scaling: {
      coef: number;
      intercept: number;
      validation_brier_raw: number;
      validation_brier_calibrated: number;
    };
  };
  limitations: string[];
}
