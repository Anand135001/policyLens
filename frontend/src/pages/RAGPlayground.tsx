import { useEffect, useState } from "react";
import type { FormEvent } from "react";

import {
  AlertCircle,
  BookOpen,
  FileText,
  LoaderCircle,
  MessageSquare,
  Search,
  Send,
} from "lucide-react";

import {
  askDocuments,
  getDocuments,
  getDocumentVersions,
  type AskResponse,
  type DocumentRecord,
  type DocumentVersion,
} from "../lib/api";

type SearchScope = "workspace" | "version";

function RAGPlaygroundPage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [versions, setVersions] = useState<DocumentVersion[]>([]);

  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [versionsLoading, setVersionsLoading] = useState(false);
  const [asking, setAsking] = useState(false);

  const [scope, setScope] = useState<SearchScope>("workspace");
  const [selectedDocumentId, setSelectedDocumentId] = useState("");
  const [selectedVersionId, setSelectedVersionId] = useState("");

  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);

  const [response, setResponse] = useState<AskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Fetch all registered documents.
  useEffect(() => {
    let ignore = false;
  
    getDocuments()
      .then((data) => {
        if (!ignore) {
          setDocuments(data);
          setError(null);
        }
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
        if (!ignore) {setDocumentsLoading(false);}
      });
  
    return () => {ignore = true;};
  }, []);

  // Fetch versions whenever the selected document changes.
  useEffect(() => {
    if (scope !== "version" || !selectedDocumentId) {
      return;
    }

    let cancelled = false;

    getDocumentVersions(selectedDocumentId)
      .then((data) => {
        if (!cancelled) {
          setVersions(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load document versions.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setVersionsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [scope, selectedDocumentId]);

  // Submit a question to the RAG backend.
  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const cleanQuestion = question.trim();

    if (cleanQuestion.length < 3) {
      setError("Please enter a question with at least 3 characters.");
      return;
    }

    if (scope === "version" && !selectedVersionId) {
      setError("Please select a document version.");
      return;
    }

    setAsking(true);
    setError(null);
    setResponse(null);

    try {
      const result = await askDocuments({
        query: cleanQuestion,
        top_k: topK,
        ...(scope === "version"
          ? { version_id: selectedVersionId }
          : {}),
      });

      setResponse(result);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to generate an answer.",
      );
    } finally {
      setAsking(false);
    }
  }

  return (
    <div className="playground-page">

      {/* Page heading */}
      <div className="playground-heading">
        <div>
          <div className="eyebrow documents-eyebrow">
            RETRIEVAL WORKSPACE
          </div>

          <h1>RAG Playground</h1>

          <p>
            Ask questions against your documents and inspect
            the evidence supporting every generated answer.
          </p>
        </div>

        <div className="playground-status">
          <span />
          Built-in RAG
        </div>
      </div>

      {/* Question form */}
      <section className="playground-query-panel">

        <div className="playground-panel-heading">
          <div className="playground-heading-icon">
            <MessageSquare size={20} />
          </div>

          <div>
            <h2>Ask your documents</h2>
            <p>
              Configure retrieval and enter your question.
            </p>
          </div>
        </div>

        <form onSubmit={handleAsk}>

          <div className="playground-controls">

            <label className="playground-field">
              Search scope

              <select
                value={scope}
                onChange={(event) => {
                  const nextScope = event.target.value as SearchScope;
                  setScope(nextScope);
                  setSelectedVersionId("");
                  setVersionsLoading(
                    nextScope === "version" && Boolean(selectedDocumentId),
                  );
                  setResponse(null);
                  setError(null);
                }}
              >
                <option value="workspace">
                  Entire workspace
                </option>

                <option value="version">
                  Specific document version
                </option>
              </select>
            </label>

            {scope === "version" && (
              <>
                <label className="playground-field">
                  Document

                  <select
                    value={selectedDocumentId}
                    disabled={documentsLoading}
                    onChange={(event) => {
                      const documentId = event.target.value;
                      setSelectedDocumentId(documentId);
                      setSelectedVersionId("");
                      setVersions([]);
                      setVersionsLoading(Boolean(documentId));
                      setResponse(null);
                      setError(null);
                    }}
                  >
                    <option value="">
                      Select a document
                    </option>

                    {documents.map((document) => (
                      <option
                        key={document.id}
                        value={document.id}
                      >
                        {document.title}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="playground-field">
                  Document version

                  <select
                    value={selectedVersionId}
                    disabled={
                      !selectedDocumentId ||
                      versionsLoading ||
                      versions.length === 0
                    }
                    onChange={(event) => {
                      setSelectedVersionId(event.target.value);
                      setResponse(null);
                      setError(null);
                    }}
                  >
                    <option value="">
                      {versionsLoading
                        ? "Loading versions..."
                        : versions.length === 0
                          ? "No versions available"
                          : "Select a version"}
                    </option>

                    {versions.map((version) => (
                      <option
                        key={version.id}
                        value={version.id}
                      >
                        {version.version_label ||
                          `Uploaded ${new Date(
                            version.created_at,
                          ).toLocaleDateString("en-IN")}`}
                      </option>
                    ))}
                  </select>
                </label>
              </>
            )}

            <label className="playground-field top-k-field">
              Retrieved passages (Top K)

              <select
                value={topK}
                onChange={(event) =>
                  setTopK(Number(event.target.value))
                }
              >
                <option value={3}>3 passages</option>
                <option value={5}>5 passages</option>
                <option value={8}>8 passages</option>
                <option value={10}>10 passages</option>
              </select>
            </label>

          </div>

          <label className="playground-question-field">
            Your question

            <textarea
              required
              minLength={3}
              maxLength={2000}
              rows={4}
              placeholder="Ask a question about your documents..."
              value={question}
              onChange={(event) =>
                setQuestion(event.target.value)
              }
            />
          </label>

          <div className="playground-form-footer">
            <span>
              {scope === "workspace"
                ? "Searching all indexed document versions."
                : "Searching only the selected document version."}
            </span>

            <button
              type="submit"
              className="primary-button playground-ask-button"
              disabled={
                asking ||
                (scope === "version" && !selectedVersionId)
              }
            >
              {asking ? (
                <>
                  <LoaderCircle size={16} className="spin" />
                  Generating...
                </>
              ) : (
                <>
                  <Send size={16} />
                  Ask PolicyLens
                </>
              )}
            </button>
          </div>

        </form>
      </section>

      {/* Error message */}
      {error && (
        <div className="document-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* Answer and evidence */}
      {asking && (
        <div className="documents-loading playground-loading">
          <LoaderCircle size={25} className="spin" />
          <p>Retrieving evidence and generating your answer...</p>
        </div>
      )}

      {response && !asking && (
        <section className="playground-results">

          <div className="playground-result-heading">
            <div>
              <div className="eyebrow documents-eyebrow">
                GENERATION RESULT
              </div>
              <h2>Answer and supporting evidence</h2>
            </div>

            <span className="playground-source-count">
              {response.sources.length} sources
            </span>
          </div>

          {/* Generated answer */}
          <article className="playground-answer-card">

            <div className="playground-card-heading">
              <div className="playground-answer-icon">
                <BookOpen size={19} />
              </div>

              <div>
                <h3>Generated answer</h3>
                <p>Question: {response.question}</p>
              </div>
            </div>

            <div className="playground-answer-text">
              {response.answer}
            </div>

          </article>

          {/* Retrieved sources */}
          <div className="playground-sources-heading">
            <div>
              <h3>Retrieved evidence</h3>
              <p>
                Inspect the passages supplied to the answer generator.
              </p>
            </div>
          </div>

          {response.sources.length === 0 ? (
            <div className="playground-no-sources">
              <Search size={23} />
              <h3>No supporting sources retrieved</h3>
              <p>
                PolicyLens did not find sufficient evidence
                for this question.
              </p>
            </div>
          ) : (
            <div className="playground-source-list">

              {response.sources.map((source) => (
                <article
                  className="playground-source-card"
                  key={source.citation}
                >

                  <div className="playground-source-top">
                    <span className="playground-citation">
                      {source.citation}
                    </span>

                    <span className="playground-source-version">
                      {source.version_label || "Unlabelled version"}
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

                  <div className="playground-source-content">
                    {source.content || "No passage text returned."}
                  </div>

                </article>
              ))}

            </div>
          )}

        </section>
      )}

      {/* Initial state */}
      {!response && !asking && (
        <section className="playground-initial-state">
          <div className="playground-initial-icon">
            <MessageSquare size={27} />
          </div>

          <h3>Ready to explore your documents?</h3>

          <p>
            Enter a question above. PolicyLens will retrieve relevant
            passages, generate an answer, and show you its evidence.
          </p>
        </section>
      )}

    </div>
  );
}

export default RAGPlaygroundPage;