import type {
  AnalysisResponse,
  EvaluationMetricsResponse,
  HealthResponse,
  HistoryListResponse,
  SystemInfoResponse,
} from "../types/forensics";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  const text = await response.text();
  let data: Record<string, unknown> = {};
  if (text) {
    try {
      data = JSON.parse(text) as Record<string, unknown>;
    } catch {
      if (!response.ok) {
        throw new Error(`Request failed (${response.status})`);
      }
      throw new Error("Invalid server response format.");
    }
  }
  if (!response.ok) {
    const detail =
      typeof data.detail === "string"
        ? data.detail
        : `Request failed with status ${response.status}.`;
    throw new Error(detail);
  }
  return data as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchSystemInfo(): Promise<SystemInfoResponse> {
  const res = await fetch(`${API_BASE_URL}/api/system`);
  return parseJsonOrThrow<SystemInfoResponse>(res);
}

export async function fetchEvaluation(): Promise<EvaluationMetricsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/evaluation`);
  return parseJsonOrThrow<EvaluationMetricsResponse>(res);
}

export async function analyzeVideo(file: File): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow<AnalysisResponse>(res);
}

export async function fetchHistory(
  search = "",
  prediction = "ALL"
): Promise<HistoryListResponse> {
  const params = new URLSearchParams();
  if (search.trim()) params.set("search", search.trim());
  if (prediction && prediction !== "ALL") params.set("prediction", prediction);
  const qs = params.toString();
  const res = await fetch(`${API_BASE_URL}/api/history${qs ? `?${qs}` : ""}`);
  return parseJsonOrThrow<HistoryListResponse>(res);
}

export async function fetchHistoryDetail(
  analysisId: string
): Promise<AnalysisResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/history/${encodeURIComponent(analysisId)}`
  );
  return parseJsonOrThrow<AnalysisResponse>(res);
}

export async function deleteHistoryItem(analysisId: string): Promise<void> {
  const res = await fetch(
    `${API_BASE_URL}/api/history/${encodeURIComponent(analysisId)}`,
    { method: "DELETE" }
  );
  await parseJsonOrThrow<{ deleted: boolean }>(res);
}

export async function clearHistory(): Promise<{ cleared_count: number }> {
  const res = await fetch(`${API_BASE_URL}/api/history?confirm=true`, {
    method: "DELETE",
  });
  return parseJsonOrThrow<{ cleared_count: number }>(res);
}

export function getReportPdfUrl(analysisId: string): string {
  return `${API_BASE_URL}/api/reports/${encodeURIComponent(analysisId)}/pdf`;
}
