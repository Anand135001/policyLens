import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  CircleHelp,
  LoaderCircle,
  Play,
  Plug,
  ShieldAlert,
} from "lucide-react";

import {
  getExternalEvaluationJob,
  getExternalEvaluationStatus,
  startExternalEvaluation,
  testExternalRagConnection,
  type ExternalEvaluationJob,
  type ExternalEvaluationStatus,
} from "../lib/api";

type Props = {
  onRunCompleted: (runId?: string) => void;
};

type BenchmarkFiles = {
  documents: File | null;
  versions: File | null;
  evidence: File | null;
  cases: File | null;
};

const EMPTY_FILES: BenchmarkFiles = {
  documents: null,
  versions: null,
  evidence: null,
  cases: null,
};

function ExternalRagEvaluation({ onRunCompleted }: Props) {
  const [status, setStatus] = useState<ExternalEvaluationStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [endpoint, setEndpoint] = useState("");
  const [testQuestion, setTestQuestion] = useState(
    "What information should your RAG application retrieve?",
  );
  const [bearerToken, setBearerToken] = useState("");
  const [timeoutSeconds, setTimeoutSeconds] = useState(30);
  const [topK, setTopK] = useState(5);
  const [projectName, setProjectName] = useState("my-rag-app");
  const [mode, setMode] = useState<"full" | "retrieval-only">("full");
  const [files, setFiles] = useState<BenchmarkFiles>(EMPTY_FILES);

  const [connection, setConnection] = useState<{
    host: string;
    retrievedCount: number;
  } | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [testingConnection, setTestingConnection] = useState(false);

  const [job, setJob] = useState<ExternalEvaluationJob | null>(null);
  const [startingRun, setStartingRun] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const onRunCompletedRef = useRef(onRunCompleted);

  useEffect(() => {
    onRunCompletedRef.current = onRunCompleted;
  }, [onRunCompleted]);

  useEffect(() => {
    let cancelled = false;

    getExternalEvaluationStatus()
      .then((result) => {
        if (!cancelled) setStatus(result);
      })
      .catch((error) => {
        if (!cancelled) {
          setStatusError(
            error instanceof Error
              ? error.message
              : "Unable to check external evaluation availability.",
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const activeJobId = job?.job_id;
  const activeJobStatus = job?.status;

  useEffect(() => {
    if (
      !activeJobId ||
      (activeJobStatus !== "queued" && activeJobStatus !== "running")
    ) {
      return;
    }

    let polling = false;
    const interval = window.setInterval(async () => {
      if (polling) return;
      polling = true;

      try {
        const updated = await getExternalEvaluationJob(activeJobId);
        setJob(updated);

        if (updated.status === "succeeded") {
          window.clearInterval(interval);
          onRunCompletedRef.current(updated.run_id ?? undefined);
        } else if (updated.status === "failed") {
          window.clearInterval(interval);
        }
      } catch (error) {
        setJobError(
          error instanceof Error
            ? error.message
            : "Unable to retrieve evaluation progress.",
        );
      } finally {
        polling = false;
      }
    }, 1800);

    return () => window.clearInterval(interval);
  }, [activeJobId, activeJobStatus]);

  function invalidateConnection() {
    setConnection(null);
    setConnectionError(null);
    setJob(null);
    setJobError(null);
  }

  async function handleTestConnection(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setTestingConnection(true);
    setConnection(null);
    setConnectionError(null);
    setJob(null);
    setJobError(null);

    try {
      const result = await testExternalRagConnection({
        endpoint: endpoint.trim(),
        testQuestion,
        bearerToken,
        timeoutSeconds,
        topK,
      });

      setConnection({
        host: result.endpoint_host,
        retrievedCount: result.retrieved_context_count,
      });
    } catch (error) {
      setConnectionError(
        error instanceof Error ? error.message : "Connection test failed.",
      );
    } finally {
      setTestingConnection(false);
    }
  }

  async function handleStartEvaluation() {
    if (
      !connection ||
      !files.documents ||
      !files.versions ||
      !files.evidence ||
      !files.cases
    ) {
      return;
    }

    setStartingRun(true);
    setJobError(null);
    setJob(null);

    try {
      const result = await startExternalEvaluation({
        endpoint: endpoint.trim(),
        projectName,
        bearerToken,
        timeoutSeconds,
        topK,
        mode,
        documentsFile: files.documents,
        versionsFile: files.versions,
        evidenceFile: files.evidence,
        casesFile: files.cases,
      });

      const now = new Date().toISOString();
      setJob({
        job_id: result.job_id,
        status: result.status,
        project_name: projectName,
        run_id: null,
        case_count: result.case_count,
        error: null,
        created_at: now,
        updated_at: now,
        started_at: null,
        completed_at: null,
      });
    } catch (error) {
      setJobError(
        error instanceof Error ? error.message : "Unable to start evaluation.",
      );
    } finally {
      setStartingRun(false);
    }
  }

  const allFilesSelected = Object.values(files).every(Boolean);
  const isJobActive = job?.status === "queued" || job?.status === "running";
  const canStart =
    Boolean(connection) &&
    allFilesSelected &&
    Boolean(projectName.trim()) &&
    !startingRun &&
    job?.status !== "queued" &&
    job?.status !== "running";

  return (
    <section className="external-evaluation-panel">
      <div className="external-panel-heading">
        <div>
          <div className="eyebrow">CONNECT YOUR OWN SYSTEM</div>
          <h2>Evaluate an external RAG application</h2>
          <p>
            Connect an HTTP endpoint, validate its response, upload your
            benchmark annotations, and run the evaluation without moving your
            RAG application into PolicyLens.
          </p>
        </div>
        <div className="external-panel-icon">
          <Plug size={22} />
        </div>
      </div>

      {statusError && (
        <div className="external-notice external-notice-error">
          <AlertCircle size={17} />
          <span>{statusError}</span>
        </div>
      )}

      {status && !status.enabled && (
        <div className="external-notice external-notice-warning">
          <ShieldAlert size={17} />
          <div>
            <strong>External runner is disabled</strong>
            <span>
              Enable POLICYLENS_EXTERNAL_EVALUATIONS_ENABLED=true in a local
              development environment, then restart the API.
            </span>
          </div>
        </div>
      )}

      {status?.enabled && status.separate_worker_required && (
        <div className="external-notice external-notice-warning external-worker-notice">
          <CircleHelp size={17} />
          <div>
            <strong>Separate evaluation worker required</strong>
            <span>
              The API stores evaluation jobs in PostgreSQL. Keep the API running
              and start this worker in a second PowerShell terminal from the repository root.
            </span>
            <pre>{'$env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) \'apps/api\')"\nuv run python -m app.services.external_evaluation_worker'}</pre>
          </div>
        </div>
      )}

      {status?.enabled && (
        <>
          <form className="external-form" onSubmit={handleTestConnection}>
            <div className="external-form-title">
              <span className="external-step-number">1</span>
              <div>
                <h3>Connect your RAG endpoint</h3>
                <p>PolicyLens sends a sample request and validates the response contract.</p>
              </div>
            </div>

            <label className="external-field external-field-wide">
              <span>HTTP endpoint URL</span>
              <input
                type="url"
                required
                disabled={isJobActive}
                value={endpoint}
                placeholder="http://127.0.0.1:8000/query"
                onChange={(event) => {
                  setEndpoint(event.target.value);
                  invalidateConnection();
                }}
              />
            </label>

            <label className="external-field external-field-wide">
              <span>Test question</span>
              <input
                type="text"
                required
                disabled={isJobActive}
                value={testQuestion}
                onChange={(event) => {
                  setTestQuestion(event.target.value);
                  invalidateConnection();
                }}
              />
            </label>

            <div className="external-form-grid">
              <label className="external-field">
                <span>Bearer token <small>Optional</small></span>
                <input
                  type="password"
                  autoComplete="off"
                  disabled={isJobActive}
                  value={bearerToken}
                  placeholder="Token for Authorization header"
                  onChange={(event) => {
                    setBearerToken(event.target.value);
                    invalidateConnection();
                  }}
                />
              </label>

              <label className="external-field">
                <span>Request timeout (seconds)</span>
                <input
                  type="number"
                  min="0.5"
                  disabled={isJobActive}
                  max="120"
                  step="0.5"
                  value={timeoutSeconds}
                  onChange={(event) => {
                    setTimeoutSeconds(Number(event.target.value));
                    invalidateConnection();
                  }}
                />
              </label>

              <label className="external-field">
                <span>Top K</span>
                <input
                  type="number"
                  min="1"
                  disabled={isJobActive}
                  max="50"
                  value={topK}
                  onChange={(event) => {
                    setTopK(Number(event.target.value));
                    invalidateConnection();
                  }}
                />
              </label>
            </div>

            <div className="external-form-actions">
              <button
                type="submit"
                className="external-primary-button"
                disabled={testingConnection || isJobActive || !endpoint.trim() || !testQuestion.trim()}
              >
                {testingConnection ? (
                  <LoaderCircle size={16} className="spin" />
                ) : (
                  <Plug size={16} />
                )}
                {testingConnection ? "Testing connection..." : "Test connection"}
              </button>

              {connection && (
                <span className="external-inline-success">
                  <CheckCircle2 size={16} />
                  Connected to {connection.host} · {connection.retrievedCount} retrieved contexts
                </span>
              )}
            </div>

            {connectionError && (
              <div className="external-notice external-notice-error">
                <AlertCircle size={17} />
                <span>{connectionError}</span>
              </div>
            )}
          </form>

          {connection && (
            <>
              <div className="external-divider" />

              <div className="external-form-title">
                <span className="external-step-number">2</span>
                <div>
                  <h3>Upload your benchmark</h3>
                  <p>
                    These files contain your ground-truth annotations. PolicyLens
                    does not invent or infer the expected evidence and versions.
                  </p>
                </div>
              </div>

              <div className="external-file-grid">
                {(
                  [
                    ["documents", "documents.jsonl", "Document identities and metadata"],
                    ["versions", "versions.jsonl", "Version keys and revision dates"],
                    ["evidence", "evidence.jsonl", "Gold and stale evidence annotations"],
                    ["cases", "cases.jsonl", "Questions, expected answers and version expectations"],
                  ] as const
                ).map(([key, label, description]) => (
                  <label className="external-file-field" key={key}>
                    <span>{label}</span>
                    <small>{description}</small>
                    <input
                      type="file"
                      accept=".jsonl,application/x-ndjson"
                      disabled={isJobActive}
                      onChange={(event) => {
                        const file = event.target.files?.[0] ?? null;
                        setFiles((current) => ({ ...current, [key]: file }));
                        setJob(null);
                        setJobError(null);
                      }}
                    />
                    <span className="external-file-name">
                      {files[key]?.name ?? "Choose a JSONL file"}
                    </span>
                  </label>
                ))}
              </div>

              <div className="external-form-grid external-run-settings">
                <label className="external-field">
                  <span>RAG system name</span>
                  <input
                    value={projectName}
                    maxLength={80}
                    disabled={isJobActive}
                    onChange={(event) => setProjectName(event.target.value)}
                  />
                </label>

                <label className="external-field">
                  <span>Evaluation mode</span>
                  <select
                    value={mode}
                    disabled={isJobActive}
                    onChange={(event) =>
                      setMode(event.target.value as "full" | "retrieval-only")
                    }
                  >
                    <option value="full">Full evaluation</option>
                    <option value="retrieval-only">Retrieval only</option>
                  </select>
                </label>
              </div>

              <div className="external-run-footer">
                <div className="external-benchmark-hint">
                  <CircleHelp size={16} />
                  {allFilesSelected
                    ? "All four benchmark files are selected."
                    : "Select all four JSONL files to continue."}
                </div>
                <button
                  type="button"
                  className="external-primary-button"
                  onClick={() => void handleStartEvaluation()}
                  disabled={!canStart}
                >
                  {startingRun ? (
                    <LoaderCircle size={16} className="spin" />
                  ) : (
                    <Play size={16} />
                  )}
                  {startingRun ? "Starting..." : "Run evaluation"}
                </button>
              </div>

              {job && (
                <div className="external-job-card">
                  <div className="external-job-top">
                    <div>
                      <strong>
                        {job.status === "succeeded"
                          ? "Evaluation completed"
                          : job.status === "failed"
                            ? "Evaluation failed"
                            : "Evaluation in progress"}
                      </strong>
                      <span>
                        {job.case_count} benchmark cases · {job.project_name}
                      </span>
                    </div>
                    <span className={"external-job-status status-" + job.status}>
                      {job.status}
                    </span>
                  </div>

                  {job.status === "queued" || job.status === "running" ? (
                    <div className="external-job-progress">
                      <LoaderCircle size={16} className="spin" />
                      PolicyLens is querying your RAG endpoint and scoring the results.
                    </div>
                  ) : null}

                  {job.status === "succeeded" && job.run_id && (
                    <div className="external-inline-success">
                      <CheckCircle2 size={16} />
                      Run {job.run_id} is now available in Benchmark history below.
                    </div>
                  )}

                  {job.status === "failed" && job.error && (
                    <div className="external-notice external-notice-error">
                      <AlertCircle size={17} />
                      <span>{job.error}</span>
                    </div>
                  )}
                </div>
              )}

              {jobError && (
                <div className="external-notice external-notice-error">
                  <AlertCircle size={17} />
                  <span>{jobError}</span>
                </div>
              )}
            </>
          )}
        </>
      )}

      <p className="external-local-note">
        <ShieldAlert size={14} />
        Local-development workflow only. The runner is disabled outside the
        development environment; do not expose this API publicly.
      </p>
    </section>
  );
}

export default ExternalRagEvaluation;
