const API_BASE = "/api/v1";

export interface DocumentRecord {
  id: string;
  title: string;
  issuing_authority: string | null;
  document_type: string | null;
  created_at: string;
}

export interface DocumentVersion {
  id: string;
  document_id: string;
  version_label: string | null;
  created_at: string;
}

async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const isFormData = options.body instanceof FormData;

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      ...(isFormData ? {} : { "Content-Type": "application/json" }),
      ...options.headers,
    },
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;

    try {
      const error = await response.json();
      message =
        typeof error.detail === "string"
          ? error.detail
          : JSON.stringify(error.detail ?? error);
    } catch {
      // Preserve the HTTP status message.
    }

    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

export function getDocuments() {
  return apiRequest<DocumentRecord[]>("/documents/");
}

export function createDocument(payload: {
  title: string;
  issuing_authority?: string;
  document_type?: string;
}) {
  return apiRequest<DocumentRecord>("/documents/", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getDocumentVersions(documentId: string) {
  return apiRequest<DocumentVersion[]>(
    `/documents/${documentId}/versions`,
  );
}

export function uploadDocumentVersion(
  documentId: string,
  file: File,
  versionLabel: string,
  sourceUrl?: string,
) {
  const formData = new FormData();
  formData.append("file", file);

  if (versionLabel.trim()) {
    formData.append("version_label", versionLabel.trim());
  }

  if (sourceUrl?.trim()) {
    formData.append("source_url", sourceUrl.trim());
  }

  return apiRequest<DocumentVersion>(
    `/documents/${documentId}/versions`,
    {
      method: "POST",
      body: formData,
    },
  );
}

export function parseDocumentVersion(
  documentId: string,
  versionId: string,
) {
  return apiRequest<{
    version_id: string;
    status: string;
    page_count: number;
    chunk_count: number;
  }>(
    `/documents/${documentId}/versions/${versionId}/parse`,
    { method: "POST" },
  );
}

export function embedDocumentVersion(
  documentId: string,
  versionId: string,
) {
  return apiRequest<{
    status: string;
    total_chunks: number;
    embedded_now: number;
    already_embedded: number;
    dimensions: number;
  }>(
    `/documents/${documentId}/versions/${versionId}/embed`,
    { method: "POST" },
  );
}

export interface AskSource {
  citation: string;
  document_title: string;
  version_label: string | null;
  pages: number[];
  section: string[];
  content: string;
}

export interface AskResponse {
  question: string;
  answer: string;
  sources: AskSource[];
}

export function askDocuments(payload: {
  query: string;
  version_id?: string;
  top_k: number;
}) {
  return apiRequest<AskResponse>("/documents/ask", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export interface CompareSource {
  source_id: string;
  document_title: string;
  pages: number[];
  section: string[];
}

export type CompareVersionsResponse =
  | {
      status: "completed";
      question: string;
      older_version: string | null;
      newer_version: string | null;
      comparison: string;
      older_sources: CompareSource[];
      newer_sources: CompareSource[];
    }
  | {
      status: "insufficient_evidence";
      message: string;
      older_version: string | null;
      newer_version: string | null;
      older_sources: CompareSource[];
      newer_sources: CompareSource[];
    };

export function compareDocumentVersions(payload: {
  query: string;
  older_version_id: string;
  newer_version_id: string;
  top_k: number;
}) {
  return apiRequest<CompareVersionsResponse>(
    "/documents/compare-versions",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export interface EvaluationRunSummary {
  run_id: string;
  system: string;
  top_k: number;
  case_count: number;
  retrieval_only: boolean;

  recall_at_k: number | null;
  precision_at_k: number | null;
  mrr: number | null;

  expected_answer_accuracy: number | null;
  end_to_end_answer_success_rate: number | null;
  gold_evidence_citation_coverage: number | null;

  generation_success_rate: number | null;
  provider_success_rate: number | null;
  provider_attempt_count: number | null;
  provider_failure_attempt_count: number | null;

  average_provider_attempt_ms: number | null;
  p95_provider_attempt_ms: number | null;

  average_retrieval_ms: number | null;
  average_generation_ms: number | null;
  average_total_ms: number | null;

  stale_evidence_case_rate: number | null;
  future_revision_leakage_rate: number | null;
  temporal_violation_case_rate: number | null;

  expected_fact_micro_coverage: number | null;

  answerable_case_count: number;
  unanswerable_case_count: number;
  case_status_counts?: Record<string, number> | null;
  diagnostic_counts?: Record<string, number> | null;
}

export interface EvaluationRunListResponse {
  count: number;
  runs: EvaluationRunSummary[];
}

export interface ProviderAttempt {
  provider: string;
  model: string | null;
  status: string;
  error_type: string | null;
  error: string | null;
  duration_ms?: number | null;
  error_category?: string | null;
}

export interface EvaluationDiagnostic {
  code: string;
  severity: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface EvaluationCase {
  case_id: string;
  question?: string;
  as_of_date?: string | null;
  answerable?: boolean;
  expected_answer?: string | null;
  case_status?: string;
  diagnostics?: EvaluationDiagnostic[];
  stale_evidence_found?: boolean;
  future_revision_found?: boolean;
  temporal_violation?: boolean;
  version_comparison?: {
    expected_version_keys?: string[];
    retrieved_version_keys?: string[];
    retrieved_versions?: Array<{
      version_key: string;
      version_label?: string | null;
      revision_date?: string | null;
    }>;
  };
  evidence_comparison?: {
    expected_gold_evidence_ids?: string[];
    retrieved_evidence_ids?: string[];
    retrieved_gold_evidence_ids?: string[];
    missing_gold_evidence_ids?: string[];
    retrieved_stale_evidence_ids?: string[];
  };
  answer_comparison?: {
    expected_answer?: string | null;
    generated_answer?: string | null;
    matched?: boolean | null;
  } | null;
  generation?: {
    status?: string | null;
    answer?: string | null;
  } | null;
  generation_status: string;

  recall_at_k: number | null;
  precision_at_k: number | null;
  mrr: number | null;

  expected_answer_match: boolean | null;
  end_to_end_answer_success: boolean | null;
  abstention_correct: boolean | null;

  gold_evidence_citation_covered: boolean | null;

  retrieval_ms: number | null;
  generation_ms: number | null;
  total_ms: number | null;

  provider_attempts?: ProviderAttempt[] | null;
  token_usage: {
    prompt_token_count: number | null;
    candidates_token_count: number | null;
    thoughts_token_count: number | null;
    total_token_count: number | null;
  };
}

export interface EvaluationRunDetail extends EvaluationRunSummary {
  cases: EvaluationCase[];

  generation_completeness_rate: number | null;
  abstention_accuracy: number | null;

  provider_success_attempt_count: number;
  provider_error_case_count: number;
  provider_rate_limit_case_count: number;

  median_provider_attempt_ms: number | null;

  provider_error_category_counts: Record<string, number>;

  provider_metrics: Record<
    string,
    {
      attempt_count: number;
      success_count: number;
      failure_count: number;
      success_rate: number | null;
      average_duration_ms: number | null;
      median_duration_ms: number | null;
      p95_duration_ms: number | null;
      failure_category_counts: Record<string, number>;
    }
  > | null ;
}

export function getEvaluations() {
  return apiRequest<EvaluationRunListResponse>(
    "/evaluations/",
  );
}

export function getEvaluation(runId: string) {
  return apiRequest<EvaluationRunDetail>(
    `/evaluations/${encodeURIComponent(runId)}`,
  );
}


export interface ExternalEvaluationStatus {
  enabled: boolean;
  environment: string;
  local_development_only: boolean;
  durable_queue?: boolean;
  separate_worker_required?: boolean;
  message: string;
}

export interface ExternalConnectionTestResponse {
  status: "connected";
  endpoint_host: string;
  retrieved_context_count: number;
  message: string;
}

export interface ExternalEvaluationJob {
  job_id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  project_name: string;
  run_id: string | null;
  case_count: number;
  error: string | null;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  completed_at: string | null;
  attempt_count?: number;
  score_file?: string;
}

export function getExternalEvaluationStatus() {
  return apiRequest<ExternalEvaluationStatus>("/evaluations/external/status");
}

export function testExternalRagConnection(payload: {
  endpoint: string;
  testQuestion: string;
  bearerToken?: string;
  timeoutSeconds: number;
  topK: number;
}) {
  const body = new FormData();
  body.append("endpoint", payload.endpoint);
  body.append("test_question", payload.testQuestion);
  body.append("timeout_seconds", String(payload.timeoutSeconds));
  body.append("top_k", String(payload.topK));
  if (payload.bearerToken) body.append("bearer_token", payload.bearerToken);

  return apiRequest<ExternalConnectionTestResponse>("/evaluations/external/test", {
    method: "POST",
    body,
  });
}

export function startExternalEvaluation(payload: {
  endpoint: string;
  projectName: string;
  bearerToken?: string;
  timeoutSeconds: number;
  topK: number;
  mode: "full" | "retrieval-only";
  documentsFile: File;
  versionsFile: File;
  evidenceFile: File;
  casesFile: File;
}) {
  const body = new FormData();
  body.append("endpoint", payload.endpoint);
  body.append("project_name", payload.projectName);
  body.append("timeout_seconds", String(payload.timeoutSeconds));
  body.append("top_k", String(payload.topK));
  body.append("mode", payload.mode);
  if (payload.bearerToken) body.append("bearer_token", payload.bearerToken);
  body.append("documents_file", payload.documentsFile);
  body.append("versions_file", payload.versionsFile);
  body.append("evidence_file", payload.evidenceFile);
  body.append("cases_file", payload.casesFile);

  return apiRequest<{ job_id: string; status: "queued"; case_count: number }>(
    "/evaluations/external/runs",
    { method: "POST", body },
  );
}

export function getExternalEvaluationJob(jobId: string) {
  return apiRequest<ExternalEvaluationJob>(
    "/evaluations/external/jobs/" + encodeURIComponent(jobId),
  );
}
