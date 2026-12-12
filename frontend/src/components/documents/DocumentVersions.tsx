import { useCallback, useEffect, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileText,
  FileUp,
  LoaderCircle,
  Play,
  RefreshCw,
  X,
} from "lucide-react";

import {
  getDocumentVersions,
  uploadDocumentVersion,
  parseDocumentVersion,
  embedDocumentVersion,
  type DocumentRecord,
  type DocumentVersion,
} from "../../lib/api";

type Props = {
  document: DocumentRecord;
  onClose: () => void;
};

type Feedback = {
  kind: "success" | "error";
  message: string;
};

const MAX_FILE_SIZE = 25 * 1024 * 1024;

function DocumentVersions({ document, onClose }: Props) {
  const [versions, setVersions] = useState<DocumentVersion[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [versionLabel, setVersionLabel] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");

  const [error, setError] = useState<string | null>(null);
  const [uploadMessage, setUploadMessage] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<Record<string, Feedback>>({});

  const loadVersions = useCallback(async () => {
    setLoading(true);
    setError(null);

    try {
      const data = await getDocumentVersions(document.id);
      setVersions(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load document versions.",
      );
    } finally {
      setLoading(false);
    }
  }, [document.id]);

  useEffect(() => {
    void loadVersions();
  }, [loadVersions]);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;

    setFile(selected);
    setUploadMessage(null);
    setError(null);
  }

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!file) {
      setUploadMessage("Please select a PDF file.");
      return;
    }

    if (file.type !== "application/pdf") {
      setUploadMessage("Only PDF files are supported.");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setUploadMessage("The PDF must be 25 MB or smaller.");
      return;
    }

    setUploading(true);
    setUploadMessage(null);
    setError(null);

    try {
      const created = await uploadDocumentVersion(
        document.id,
        file,
        versionLabel,
        sourceUrl,
      );

      setVersions((current) => [created, ...current]);
      setFile(null);
      setVersionLabel("");
      setSourceUrl("");
      setUploadMessage("PDF uploaded successfully.");

    } catch (err) {
      setUploadMessage(
        err instanceof Error
          ? err.message
          : "PDF upload failed.",
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleParse(version: DocumentVersion) {
    const actionKey = `${version.id}:parse`;

    setBusyAction(actionKey);
    setFeedback((current) => {
      const next = { ...current };
      delete next[version.id];
      return next;
    });

    try {
      const result = await parseDocumentVersion(
        document.id,
        version.id,
      );

      setFeedback((current) => ({
        ...current,
        [version.id]: {
          kind: "success",
          message:
            `Parsing completed: ${result.page_count} pages, ` +
            `${result.chunk_count} chunks created.`,
        },
      }));
    } catch (err) {
      setFeedback((current) => ({
        ...current,
        [version.id]: {
          kind: "error",
          message:
            err instanceof Error
              ? err.message
              : "Document parsing failed.",
        },
      }));
    } finally {
      setBusyAction(null);
    }
  }

  async function handleEmbed(version: DocumentVersion) {
    const actionKey = `${version.id}:embed`;

    setBusyAction(actionKey);
    setFeedback((current) => {
      const next = { ...current };
      delete next[version.id];
      return next;
    });

    try {
      const result = await embedDocumentVersion(
        document.id,
        version.id,
      );

      if (result.total_chunks === 0) {
        setFeedback((current) => ({
          ...current,
          [version.id]: {
            kind: "error",
            message: "No chunks found. Parse the PDF before embedding.",
          },
        }));
      } else {
        setFeedback((current) => ({
          ...current,
          [version.id]: {
            kind: "success",
            message:
              `Embedding completed: ${result.embedded_now} new embeddings, ` +
              `${result.already_embedded} already existed ` +
              `(${result.dimensions} dimensions).`,
          },
        }));
      }
    } catch (err) {
      setFeedback((current) => ({
        ...current,
        [version.id]: {
          kind: "error",
          message:
            err instanceof Error
              ? err.message
              : "Embedding generation failed.",
        },
      }));
    } finally {
      setBusyAction(null);
    }
  }

  function formatDate(value: string) {
    return new Date(value).toLocaleDateString("en-IN", {
      day: "2-digit",
      month: "short",
      year: "numeric",
    });
  }

  return (
    <section className="version-manager">
      <div className="version-manager-heading">
        <div>
          <div className="eyebrow documents-eyebrow">
            DOCUMENT WORKFLOW
          </div>
          <h2>{document.title}</h2>
          <p>
            Upload revisions, extract document content, and prepare
            chunks for semantic retrieval.
          </p>
        </div>

        <button
          className="icon-button"
          onClick={onClose}
          aria-label="Close version manager"
        >
          <X size={19} />
        </button>
      </div>

      {error && (
        <div className="document-error">
          <AlertCircle size={17} />
          <span>{error}</span>
        </div>
      )}

      <div className="version-upload-panel">
        <div className="version-section-heading">
          <div className="version-heading-icon">
            <FileUp size={20} />
          </div>
          <div>
            <h3>Upload a new version</h3>
            <p>PDF files up to 25 MB are supported.</p>
          </div>
        </div>

        <form onSubmit={handleUpload}>
          <label className="form-field">
            PDF file <span>*</span>
            <input
              type="file"
              accept="application/pdf,.pdf"
              onChange={handleFileChange}
            />
          </label>

          {file && (
            <div className="selected-file">
              <FileText size={16} />
              <span>{file.name}</span>
              <span>{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
            </div>
          )}

          <div className="document-form-grid version-form-grid">
            <label className="form-field">
              Version label
              <input
                placeholder="e.g. 2025 edition"
                value={versionLabel}
                onChange={(event) =>
                  setVersionLabel(event.target.value)
                }
              />
            </label>

            <label className="form-field">
              Source URL
              <input
                type="url"
                placeholder="https://example.gov.in/document.pdf"
                value={sourceUrl}
                onChange={(event) =>
                  setSourceUrl(event.target.value)
                }
              />
            </label>
          </div>

          {uploadMessage && (
            <div
              className={
                uploadMessage.includes("successfully")
                  ? "version-feedback success"
                  : "version-feedback error"
              }
            >
              {uploadMessage.includes("successfully") ? (
                <CheckCircle2 size={16} />
              ) : (
                <AlertCircle size={16} />
              )}
              {uploadMessage}
            </div>
          )}

          <div className="version-upload-actions">
            <button
              type="submit"
              className="primary-button form-submit"
              disabled={uploading}
            >
              {uploading ? (
                <>
                  <LoaderCircle size={16} className="spin" />
                  Uploading...
                </>
              ) : (
                <>
                  <FileUp size={16} />
                  Upload PDF
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      <div className="version-list-panel">
        <div className="version-list-heading">
          <div>
            <h3>Version history</h3>
            <p>{versions.length} uploaded versions</p>
          </div>

          <button
            className="refresh-button"
            onClick={() => void loadVersions()}
            disabled={loading}
          >
            <RefreshCw
              size={15}
              className={loading ? "spin" : ""}
            />
            Refresh
          </button>
        </div>

        {loading ? (
          <div className="documents-loading">
            <LoaderCircle size={23} className="spin" />
            <p>Loading versions...</p>
          </div>
        ) : versions.length === 0 ? (
          <div className="documents-empty">
            <div className="empty-icon">
              <FileText size={24} />
            </div>
            <h3>No versions uploaded</h3>
            <p>Upload a PDF to create the first document version.</p>
          </div>
        ) : (
          <div className="version-list">
            {versions.map((version) => {
              const parseKey = `${version.id}:parse`;
              const embedKey = `${version.id}:embed`;

              return (
                <article className="version-card" key={version.id}>
                  <div className="version-card-main">
                    <div className="version-file-icon">
                      <FileText size={19} />
                    </div>

                    <div className="version-card-details">
                      <strong>
                        {version.version_label || "Unnamed version"}
                      </strong>
                      <span>
                        Uploaded {formatDate(version.created_at)}
                      </span>
                      <span className="version-id" title={version.id}>
                        ID: {version.id}
                      </span>
                    </div>
                  </div>

                  <div className="version-actions">
                    <button
                      className="version-action-button parse-button"
                      disabled={busyAction !== null}
                      onClick={() => void handleParse(version)}
                    >
                      {busyAction === parseKey ? (
                        <LoaderCircle size={15} className="spin" />
                      ) : (
                        <Play size={15} />
                      )}
                      Parse PDF
                    </button>

                    <button
                      className="version-action-button embed-button"
                      disabled={busyAction !== null}
                      onClick={() => void handleEmbed(version)}
                    >
                      {busyAction === embedKey ? (
                        <LoaderCircle size={15} className="spin" />
                      ) : (
                        <Database size={15} />
                      )}
                      Generate embeddings
                    </button>
                  </div>

                  {feedback[version.id] && (
                    <div
                      className={`version-feedback ${feedback[version.id].kind}`}
                    >
                      {feedback[version.id].kind === "success" ? (
                        <CheckCircle2 size={16} />
                      ) : (
                        <AlertCircle size={16} />
                      )}
                      {feedback[version.id].message}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </div>

      <div className="version-workflow-note">
        <strong>Recommended order</strong>
        <span>Upload PDF → Parse PDF → Generate embeddings.</span>
        <span>
          Embedding generation requires a working Gemini API key.
        </span>
      </div>
    </section>
  );
}

export default DocumentVersions;
