import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { ChevronRight } from "lucide-react";
import DocumentVersions from  "../components/documents/DocumentVersions" 
import {
  FileText,
  Plus,
  Search,
  RefreshCw,
  X,
  Building2,
  CalendarDays,
  AlertCircle,
  LoaderCircle,
} from "lucide-react";

import {
  getDocuments,
  createDocument,
  type DocumentRecord,
} from "../lib/api";


function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [showForm, setShowForm] = useState(false);
  const [selectedDocument, setSelectedDocument] = useState<DocumentRecord | null>(null);   

  const [form, setForm] = useState({
    title: "",
    issuing_authority: "",
    document_type: "",
  });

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
      .finally(() => {if (!ignore) { setLoading(false); }
      });
    return () => { ignore = true; };
  }, []);

  async function handleRefresh() {
    setLoading(true);
    setError(null);
  
    try {
      const data = await getDocuments();
      setDocuments(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load documents.",
      );
    } finally {
      setLoading(false);
    }
  }

  const filteredDocuments = useMemo(() => {
    const query = search.trim().toLowerCase();

    if (!query) return documents;

    return documents.filter((document) =>
      [
        document.title,
        document.issuing_authority ?? "",
        document.document_type ?? "",
      ]
        .join(" ")
        .toLowerCase()
        .includes(query),
    );
  }, [documents, search]);

  async function handleCreateDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!form.title.trim()) {
      setError("Document title is required.");
      return;
    }

    setSaving(true);
    setError(null);

    try {
      const created = await createDocument({
        title: form.title.trim(),
        issuing_authority: form.issuing_authority.trim() || undefined,
        document_type: form.document_type.trim() || undefined,
      });

      setDocuments((current) => [created, ...current]);

      setForm({
        title: "",
        issuing_authority: "",
        document_type: "",
      });

      setShowForm(false);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to create document.",
      );
    } finally {
      setSaving(false);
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
    <div className="documents-page">
      <div className="documents-heading">
        <div>
          <div className="eyebrow documents-eyebrow">
            KNOWLEDGE MANAGEMENT
          </div>
          <h1>Documents</h1>
          <p>
            Manage your source documents and their revisions.
            Prepare them for reliable retrieval.
          </p>
        </div>

        <button
          className="primary-button document-create-button"
          onClick={() => {
            setError(null);
            setShowForm(true);
          }}
        >
          <Plus size={17} />
          Add document
        </button>
      </div>

      <div className="document-summary">
        <div className="document-summary-icon">
          <FileText size={22} />
        </div>
        <div>
          <span>Total documents</span>
          <strong>{loading ? "—" : documents.length}</strong>
        </div>
      </div>

      {error && (
        <div className="document-error">
          <AlertCircle size={18} />
          <span>{error}</span>
          <button
            onClick={() => setError(null)}
            aria-label="Dismiss error"
          >
            <X size={16} />
          </button>
        </div>
      )}

      {showForm && (
        <section className="document-form-panel">
          <div className="document-form-heading">
            <div>
              <h2>Create a document</h2>
              <p>Register a source document in PolicyLens.</p>
            </div>

            <button
              className="icon-button"
              onClick={() => setShowForm(false)}
              aria-label="Close form"
            >
              <X size={19} />
            </button>
          </div>

          <form onSubmit={handleCreateDocument}>
            <div className="document-form-grid">
              <label className="form-field full-width">
                Document title <span>*</span>
                <input
                  required
                  maxLength={500}
                  placeholder="e.g. Employee Handbook"
                  value={form.title}
                  onChange={(event) =>
                    setForm({
                      ...form,
                      title: event.target.value,
                    })
                  }
                />
              </label>

              <label className="form-field">
                Issuing authority
                <input
                  maxLength={255}
                  placeholder="e.g. Government of India"
                  value={form.issuing_authority}
                  onChange={(event) =>
                    setForm({
                      ...form,
                      issuing_authority: event.target.value,
                    })
                  }
                />
              </label>

              <label className="form-field">
                Document type
                <input
                  maxLength={100}
                  placeholder="e.g. Operational Guidelines"
                  value={form.document_type}
                  onChange={(event) =>
                    setForm({
                      ...form,
                      document_type: event.target.value,
                    })
                  }
                />
              </label>
            </div>

            <div className="document-form-actions">
              <button
                type="button"
                className="secondary-form-button"
                onClick={() => setShowForm(false)}
                disabled={saving}
              >
                Cancel
              </button>

              <button
                type="submit"
                className="primary-button form-submit"
                disabled={saving}
              >
                {saving ? (
                  <>
                    <LoaderCircle size={16} className="spin" />
                    Creating...
                  </>
                ) : (
                  <>
                    <Plus size={16} />
                    Create document
                  </>
                )}
              </button>
            </div>
          </form>
        </section>
      )}

      <section className="documents-list-panel">
        <div className="documents-list-heading">
          <div>
            <h2>All documents</h2>
            <p>Source documents registered in your workspace.</p>
          </div>

          <button
            className="refresh-button"
            onClick={() => void handleRefresh()}
            disabled={loading}
          >
            <RefreshCw
              size={15}
              className={loading ? "spin" : ""}
            />
            Refresh
          </button>
        </div>

        <div className="document-search">
          <Search size={17} />
          <input
            placeholder="Search documents, authorities or types..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>

        {loading ? (
          <div className="documents-loading">
            <LoaderCircle size={24} className="spin" />
            <p>Loading documents...</p>
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div className="documents-empty">
            <div className="empty-icon">
              <FileText size={25} />
            </div>

            <h3>
              {documents.length === 0
                ? "No documents yet"
                : "No matching documents"}
            </h3>

            <p>
              {documents.length === 0
                ? "Create your first document to start building your knowledge base."
                : "Try a different search term."}
            </p>

            {documents.length === 0 && (
              <button
                className="primary-button"
                onClick={() => setShowForm(true)}
              >
                <Plus size={16} />
                Create your first document
              </button>
            )}
          </div>
        ) : (
          <div className="document-table-wrapper">
            <table className="document-table">
              <thead>
                <tr>
                  <th>DOCUMENT</th>
                  <th>ISSUING AUTHORITY</th>
                  <th>TYPE</th>
                  <th>CREATED</th>
                  <th>ACTIONS</th>
                </tr>
              </thead>

              <tbody>
                {filteredDocuments.map((document) => (
                  <tr key={document.id}>
                    <td>
                      <div className="document-title-cell">
                        <div className="document-file-icon">
                          <FileText size={18} />
                        </div>
                        <div>
                          <strong>{document.title}</strong>
                          <span title={document.id}>
                            ID: {document.id.slice(0, 8)}...
                          </span>
                        </div>
                      </div>
                    </td>

                    <td>
                      <span className="document-metadata">
                        <Building2 size={14} />
                        {document.issuing_authority || "—"}
                      </span>
                    </td>

                    <td>
                      <span className="document-type">
                        {document.document_type || "Unspecified"}
                      </span>
                    </td>

                    <td>
                      <span className="document-metadata">
                        <CalendarDays size={14} />
                        {formatDate(document.created_at)}
                      </span>
                    </td>

                    <td>
                      <button
                        className="manage-versions-button"
                        onClick={() => setSelectedDocument(document)}
                      >
                        Manage versions
                        <ChevronRight size={15} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="documents-footer">
          Showing {filteredDocuments.length} of {documents.length} documents
        </div>
      
      </section>

      {selectedDocument && (
         <DocumentVersions
           document={selectedDocument}
           onClose={() => setSelectedDocument(null)}
         />
      )}

    </div>
  );
}

export default DocumentsPage;
