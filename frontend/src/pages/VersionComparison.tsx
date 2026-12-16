import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import ReactMarkdown from "react-markdown";
import {
  AlertCircle,
  ArrowLeftRight,
  FileText,
  GitCompareArrows,
  LoaderCircle,
} from "lucide-react";

import {
  compareDocumentVersions,
  getDocuments,
  getDocumentVersions,
  type CompareSource,
  type CompareVersionsResponse,
  type DocumentRecord,
  type DocumentVersion,
} from "../lib/api";

function VersionComparisonPage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [versions, setVersions] = useState<DocumentVersion[]>([]);

  const [selectedDocumentId, setSelectedDocumentId] = useState("");
  const [olderVersionId, setOlderVersionId] = useState("");
  const [newerVersionId, setNewerVersionId] = useState("");

  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);

  const [loadingDocuments, setLoadingDocuments] = useState(true);
  const [loadingVersions, setLoadingVersions] = useState(false);
  const [comparing, setComparing] = useState(false);

  const [result, setResult] =
    useState<CompareVersionsResponse | null>(null);

  const [error, setError] = useState<string | null>(null);

  // Load documents.
  useEffect(() => {
    let ignore = false;

    getDocuments()
      .then((data) => {
        if (!ignore) setDocuments(data);
      })
      .catch((err) => {
        if (!ignore) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load documents.",
          );
        }
      })
      .finally(() => {
        if (!ignore) setLoadingDocuments(false);
      });

    return () => {
      ignore = true;
    };
  }, []);

  // Load versions of the selected document.
  useEffect(() => {
    if (!selectedDocumentId) return;

    let cancelled = false;

    getDocumentVersions(selectedDocumentId)
      .then((data) => {
        if (!cancelled) setVersions(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load versions.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingVersions(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedDocumentId]);

  // Submit comparison request.
  async function handleCompare(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (question.trim().length < 3) {
      setError("Please enter a question with at least 3 characters.");
      return;
    }

    if (!olderVersionId || !newerVersionId) {
      setError("Please select both document versions.");
      return;
    }

    if (olderVersionId === newerVersionId) {
      setError("Please select two different versions.");
      return;
    }

    setComparing(true);
    setError(null);
    setResult(null);

    try {
      const data = await compareDocumentVersions({
        query: question.trim(),
        older_version_id: olderVersionId,
        newer_version_id: newerVersionId,
        top_k: topK,
      });

      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Version comparison failed.",
      );
    } finally {
      setComparing(false);
    }
  }

  function renderSources(sources: CompareSource[]) {
    if (sources.length === 0) {
      return <p className="comparison-no-source">No evidence retrieved.</p>;
    }

    return sources.map((source) => (
      <article className="comparison-source" key={source.source_id}>
        <div className="playground-source-top">
          <span className="playground-citation">
            {source.source_id}
          </span>
        </div>

        <h4>{source.document_title}</h4>

        <div className="playground-source-metadata">
          <span>
            <FileText size={14} />
            Pages: {source.pages.length
              ? source.pages.join(", ")
              : "Not specified"}
          </span>

          <span>
            Section: {source.section.length
              ? source.section.join(" / ")
              : "Not specified"}
          </span>
        </div>
      </article>
    ));
  }

  return (
    <div className="comparison-page">

      <div className="comparison-heading">
        <div>
          <div className="eyebrow documents-eyebrow">
            DOCUMENT INTELLIGENCE
          </div>

          <h1>Version Comparison</h1>

          <p>
            Compare different revisions of a document and
            understand how the retrieved evidence changes.
          </p>
        </div>

        <div className="playground-status">
          <span />
          Version analysis
        </div>
      </div>

      {/* Comparison form */}
      <section className="comparison-form-panel">

        <div className="playground-panel-heading">
          <div className="playground-heading-icon">
            <GitCompareArrows size={20} />
          </div>

          <div>
            <h2>Configure comparison</h2>
            <p>
              Select one document and two different versions.
            </p>
          </div>
        </div>

        <form onSubmit={handleCompare}>

          <label className="comparison-field">
            Document

            <select
              value={selectedDocumentId}
              disabled={loadingDocuments}
              onChange={(event) => {
                const id = event.target.value;

                setSelectedDocumentId(id);
                setVersions([]);
                setOlderVersionId("");
                setNewerVersionId("");
                setLoadingVersions(Boolean(id));
                setResult(null);
                setError(null);
              }}
            >
              <option value="">
                {loadingDocuments
                  ? "Loading documents..."
                  : "Select a document"}
              </option>

              {documents.map((document) => (
                <option key={document.id} value={document.id}>
                  {document.title}
                </option>
              ))}
            </select>
          </label>

          <div className="comparison-version-grid">

            <label className="comparison-field">
              Older version

              <select
                value={olderVersionId}
                disabled={
                  !selectedDocumentId ||
                  loadingVersions ||
                  versions.length === 0
                }
                onChange={(event) => {
                  setOlderVersionId(event.target.value);
                  setResult(null);
                  setError(null);
                }}
              >
                <option value="">
                  Select older version
                </option>

                {versions.map((version) => (
                  <option
                    key={version.id}
                    value={version.id}
                    disabled={version.id === newerVersionId}
                  >
                    {version.version_label || "Unnamed version"}
                  </option>
                ))}
              </select>
            </label>

            <div className="comparison-between-icon">
              <ArrowLeftRight size={20} />
            </div>

            <label className="comparison-field">
              Newer version

              <select
                value={newerVersionId}
                disabled={
                  !selectedDocumentId ||
                  loadingVersions ||
                  versions.length === 0
                }
                onChange={(event) => {
                  setNewerVersionId(event.target.value);
                  setResult(null);
                  setError(null);
                }}
              >
                <option value="">
                  Select newer version
                </option>

                {versions.map((version) => (
                  <option
                    key={version.id}
                    value={version.id}
                    disabled={version.id === olderVersionId}
                  >
                    {version.version_label || "Unnamed version"}
                  </option>
                ))}
              </select>
            </label>

          </div>

          {loadingVersions && (
            <div className="comparison-loading">
              <LoaderCircle size={16} className="spin" />
              Loading document versions...
            </div>
          )}

          {selectedDocumentId &&
            !loadingVersions &&
            versions.length < 2 && (
              <p className="comparison-hint">
                At least two uploaded versions are required.
              </p>
            )}

          <div className="comparison-options">
            <label className="comparison-field">
              Retrieved passages (Top K)

              <select
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
              >
                <option value={3}>3 passages</option>
                <option value={5}>5 passages</option>
                <option value={8}>8 passages</option>
                <option value={10}>10 passages</option>
              </select>
            </label>
          </div>

          <label className="comparison-field comparison-question">
            What would you like to compare?

            <textarea
              required
              minLength={3}
              maxLength={2000}
              rows={4}
              placeholder="e.g. What changed in the approved procurement methods?"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
            />
          </label>

          <div className="playground-form-footer">
            <span>
              Both versions must belong to the same document.
            </span>

            <button
              type="submit"
              className="primary-button playground-ask-button"
              disabled={
                comparing ||
                loadingVersions ||
                !olderVersionId ||
                !newerVersionId
              }
            >
              {comparing ? (
                <>
                  <LoaderCircle size={16} className="spin" />
                  Comparing...
                </>
              ) : (
                <>
                  <GitCompareArrows size={16} />
                  Compare versions
                </>
              )}
            </button>
          </div>

        </form>
      </section>

      {error && (
        <div className="document-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {comparing && (
        <div className="documents-loading">
          <LoaderCircle size={25} className="spin" />
          <p>Retrieving evidence and comparing document versions...</p>
        </div>
      )}

      {/* Comparison results */}
      {result && !comparing && (
        <section className="comparison-results">

          <div className="comparison-result-heading">
            <div>
              <div className="eyebrow documents-eyebrow">
                COMPARISON RESULT
              </div>
              <h2>Analysis and supporting evidence</h2>
            </div>

            <span className="playground-source-count">
              {result.older_sources.length +
                result.newer_sources.length} sources
            </span>
          </div>

          {result.status === "completed" ? (
            <article className="comparison-analysis">
              <div className="playground-card-heading">
                <div className="playground-answer-icon">
                  <GitCompareArrows size={19} />
                </div>

                <div>
                  <h3>Version analysis</h3>
                  <p>
                    {result.older_version} → {result.newer_version}
                  </p>
                </div>
              </div>

              <div className="playground-answer-text comparison-markdown">
                <ReactMarkdown>
                  {result.comparison}
                </ReactMarkdown>
              </div>
            </article>
          ) : (
            <div className="document-error">
              <AlertCircle size={18} />
              <span>{result.message}</span>
            </div>
          )}

          <div className="comparison-result-grid">

            <section className="comparison-source-panel">
              <h3>
                <span className="comparison-dot older" />
                Older version
              </h3>

              {result.older_version && (
                <p>{result.older_version}</p>
              )}

              {renderSources(result.older_sources)}
            </section>

            <section className="comparison-source-panel">
              <h3>
                <span className="comparison-dot newer" />
                Newer version
              </h3>

              {result.newer_version && (
                <p>{result.newer_version}</p>
              )}

              {renderSources(result.newer_sources)}
            </section>

          </div>

          <p className="comparison-disclaimer">
            This comparison is based on retrieved passages, not
            a full-document, line-by-line comparison.
          </p>

        </section>
      )}

      {!result && !comparing && (
        <section className="playground-initial-state">
          <div className="playground-initial-icon">
            <GitCompareArrows size={27} />
          </div>

          <h3>Understand how documents evolve</h3>

          <p>
            Select two versions and ask a question to see how
            their retrieved evidence and generated answers differ.
          </p>
        </section>
      )}

    </div>
  );
}

export default VersionComparisonPage;