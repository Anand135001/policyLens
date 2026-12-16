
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