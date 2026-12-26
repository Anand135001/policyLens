import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  RefreshCw,
  ShieldCheck,
  Target,
  Zap,
} from "lucide-react";

import {
  getEvaluations,
  getEvaluation,
  type EvaluationRunSummary,
  type EvaluationRunDetail,
  type EvaluationCase,
} from "../lib/api";

import ExternalRagEvaluation from "../components/ExternalRagEvaluation";
import EvaluationRunComparison from "../components/EvaluationRunComparison";
import "./Evaluations.css";

function formatPercent(value: number | null | undefined) {
  if (value == null) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

function formatDuration(value: number | null | undefined) {
  if (value == null) return "N/A";
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${value.toFixed(0)} ms`;
}

function formatRunDate(runId: string) {
  const match = runId.match(
    /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_[A-Za-z0-9]+)?$/
  );

  if (!match) return runId;

  const [, year, month, day, hour, minute, second] = match;

  const date = new Date(
    Date.UTC(
      Number(year),
      Number(month) - 1,
      Number(day),
      Number(hour),
      Number(minute),
      Number(second),
    )
  );

  return date.toLocaleString("en-IN", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: true,
  });
}

function formatStatus(status: string) {
  return status.replaceAll("_", " ");
}

function answerResult(item: EvaluationCase) {
  if (item.generation_status === "generation_failed") {
    return "Not completed";
  }

  if (item.end_to_end_answer_success != null) {
    return item.end_to_end_answer_success
      ? "Successful"
      : "Unsuccessful";
  }

  if (item.abstention_correct != null) {
    return item.abstention_correct
      ? "Correct abstention"
      : "Incorrect abstention";
  }

  return "N/A";
}

function MetricCard({
  label,
  value,
  description,
  icon: Icon,
}: {
  label: string;
  value: string;
  description: string;
  icon: typeof Activity;
}) {
  return (
    <article className="evaluation-metric-card">
      <div className="evaluation-metric-top">
        <span>{label}</span>
        <div className="evaluation-metric-icon">
          <Icon size={19} />
        </div>
      </div>

      <strong className="evaluation-metric-value">{value}</strong>
      <span className="evaluation-metric-description">
        {description}
      </span>
    </article>
  );
}

function EvaluationsPage() {
  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [selectedRun, setSelectedRun] = useState<EvaluationRunDetail | null>(null);

  const [loadingRuns, setLoadingRuns] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const [listError, setListError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [detailRefreshKey, setDetailRefreshKey] = useState(0);

  // Load all benchmark run summaries.
  const loadRuns = useCallback(async (preferredRunId?: string) => {
    setLoadingRuns(true);
    setListError(null);
    setDetailRefreshKey((current) => current + 1);

    try {
      const response = await getEvaluations();

      setRuns(response.runs);

      setSelectedRunId((current) => {
        if (preferredRunId && response.runs.some((run) => run.run_id === preferredRunId)) {
          return preferredRunId;
        }
        if (current && response.runs.some((run) => run.run_id === current)) {
          return current;
        }

        return response.runs[0]?.run_id ?? "";
      });
    } catch (error) {
      setListError(
        error instanceof Error
          ? error.message
          : "Unable to load evaluation runs.",
      );
    } finally {
      setLoadingRuns(false);
    }
  }, []);

  useEffect(() => {
    let ignore = false;

    getEvaluations()
      .then((response) => {
        if (ignore) return;

        setRuns(response.runs);

        setSelectedRunId((current) => {
          if (
            current &&
            response.runs.some((run) => run.run_id === current)
          ) {
            return current;
          }

          return response.runs[0]?.run_id ?? "";
        });
      })
      .catch((error) => {
        if (!ignore) {
          setListError(
            error instanceof Error
              ? error.message
              : "Unable to load evaluation runs.",
          );
        }
      })
      .finally(() => {
        if (!ignore) {
          setLoadingRuns(false);
        }
      });

    return () => {
      ignore = true;
    };
  }, []);

  // Load full details whenever the selected run changes.
  useEffect(() => {
    if (!selectedRunId) return;

    let ignore = false;

    async function loadRunDetail() {
      setLoadingDetail(true);
      setDetailError(null);

      try {
        const data = await getEvaluation(selectedRunId);

        if (!ignore) {
          setSelectedRun(data);
        }
      } catch (error) {
        if (!ignore) {
          setDetailError(
            error instanceof Error
              ? error.message
              : "Unable to load evaluation details.",
          );
        }
      } finally {
        if (!ignore) {
          setLoadingDetail(false);
        }
      }
    }

    void loadRunDetail();

    return () => {ignore = true; };
  }, [selectedRunId, detailRefreshKey]);

  const selectedSummary = useMemo(
    () => runs.find((run) => run.run_id === selectedRunId),
    [runs, selectedRunId],
  );

  const providerEntries = useMemo(
    () => Object.entries(selectedRun?.provider_metrics ?? {}),
    [selectedRun],
  );

  return (
    <div className="evaluations-page">
      <section className="evaluations-heading">
        <div>
          <div className="eyebrow">
            RELIABILITY MONITORING
          </div>

          <h1>Evaluations</h1>

          <p>
            Measure retrieval quality, answer accuracy and generation
            provider reliability across your benchmark runs.
          </p>
        </div>

        <button
          className="secondary-form-button evaluation-refresh"
          onClick={() => void loadRuns()}
          disabled={loadingRuns}
        >
          <RefreshCw
            size={16}
            className={loadingRuns ? "spin" : ""}
          />
          Refresh
        </button>
      </section>

      <ExternalRagEvaluation onRunCompleted={loadRuns} />

      {listError && (
        <div className="evaluation-error">
          <AlertCircle size={18} />
          <span>{listError}</span>
        </div>
      )}

      <section className="evaluation-section">
        <div className="evaluation-section-heading">
          <div>
            <h2>Benchmark history</h2>
            <p>
              {runs.length} scored benchmark runs available.
              Select a run to inspect its results.
            </p>
          </div>
        </div>

        {loadingRuns ? (
          <div className="evaluation-empty">
            Loading benchmark runs...
          </div>
        ) : listError && runs.length === 0 ? (
            null
        ): runs.length === 0 ? (
          <div className="evaluation-empty">
            <Activity size={25} />
            <h3>No benchmark results found</h3>
            <p>
              Run and score a benchmark to see its results here.
            </p>
          </div>
        ) : (
          <div className="evaluation-table-wrapper">
            <table className="evaluation-table">
              <thead>
                <tr>
                  <th>Benchmark run</th>
                  <th>System</th>
                  <th>Cases</th>
                  <th>Outcome</th>
                  <th>Recall@K</th>
                  <th>MRR</th>
                  <th>Generation</th>
                  <th>Provider success</th>
                </tr>
              </thead>

              <tbody>
                {runs.map((run) => (
                  <tr
                    key={run.run_id}
                    className={
                      selectedRunId === run.run_id ? "selected" : ""
                    }
                  >
                    <td>
                      <button
                        className="evaluation-run-select"
                        onClick={() => setSelectedRunId(run.run_id)}
                        aria-pressed={selectedRunId === run.run_id}
                      >
                        {formatRunDate(run.run_id)}
                      </button>
                    </td>

                    <td>
                      <span className="system-label">
                        {run.system}
                      </span>
                    </td>

                    <td>{run.case_count}</td>
                    <td>
                      {run.case_status_counts
                        ? (run.case_status_counts.passed ?? 0) + " passed · " +
                          (run.case_status_counts.failed ?? 0) + " failed"
                        : "N/A"}
                    </td>
                    <td>{formatPercent(run.recall_at_k)}</td>
                    <td>
                      {run.mrr == null ? "N/A" : run.mrr.toFixed(2)}
                    </td>
                    <td>{formatPercent(run.generation_success_rate)}</td>
                    <td>{formatPercent(run.provider_success_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <EvaluationRunComparison runs={runs} />

      {selectedRunId && (
        <section className="evaluation-section">
          <div className="evaluation-section-heading">
            <div>
              <div className="eyebrow">
                SELECTED BENCHMARK
              </div>

              <h2>{selectedRunId}</h2>

              <p>
                {selectedSummary?.system} retrieval · Top K:{" "}
                {selectedSummary?.top_k} ·{" "}
                {selectedSummary?.case_count} cases
              </p>
              {selectedSummary?.case_status_counts && (
                <div className="evaluation-run-outcome">
                  <span className="evaluation-run-completed">Run completed</span>
                  <strong>
                    {selectedSummary.case_status_counts.passed ?? 0} passed ·{" "}
                    {selectedSummary.case_status_counts.failed ?? 0} failed
                  </strong>
                </div>
              )}
            </div>

            {selectedSummary?.retrieval_only && (
              <span className="evaluation-tag">
                Retrieval only
              </span>
            )}
          </div>

          {loadingDetail && (
            <div className="evaluation-empty">
              Loading evaluation details...
            </div>
          )}

          {detailError && (
            <div className="evaluation-error">
              <AlertCircle size={18} />
              <span>{detailError}</span>
            </div>
          )}
          {selectedRun && selectedRun.run_id === selectedRunId && !loadingDetail && (
            <>
              <div className="evaluation-metrics-grid">
                <MetricCard
                  label="Recall@K"
                  value={formatPercent(selectedRun.recall_at_k)}
                  description="Relevant evidence retrieved"
                  icon={Target}
                />

                <MetricCard
                  label="Precision@K"
                  value={formatPercent(selectedRun.precision_at_k)}
                  description="Relevant chunks in top K"
                  icon={Activity}
                />

                <MetricCard
                  label="Answer success"
                  value={formatPercent(selectedRun.end_to_end_answer_success_rate)}
                  description={`${selectedRun.answerable_case_count} answerable cases`}
                  icon={ShieldCheck}
                />

                <MetricCard
                  label="Provider success"
                  value={formatPercent(selectedRun.provider_success_rate)}
                  description={
                      selectedRun.retrieval_only
                        ? "Generation not run"
                        : selectedRun.provider_attempt_count == null
                          ? "Attempt data unavailable"
                          : `${selectedRun.provider_attempt_count} provider attempts`
                    }
                  icon={Zap}
                />
              </div>

              <div className="evaluation-detail-grid">
                <article className="evaluation-panel">
                  <div className="evaluation-panel-heading">
                    <div>
                      <h3>Execution performance</h3>
                      <p>Average execution time</p>
                    </div>
                  </div>

                  <div className="evaluation-stat-list">
                    <div>
                      <span>Retrieval time</span>
                      <strong>
                        {formatDuration(selectedRun.average_retrieval_ms)}
                      </strong>
                    </div>

                    <div>
                      <span>Generation time</span>
                      <strong>
                        {formatDuration(selectedRun.average_generation_ms)}
                      </strong>
                    </div>

                    <div>
                      <span>Total time</span>
                      <strong>
                        {formatDuration(selectedRun.average_total_ms)}
                      </strong>
                    </div>

                    <div>
                      <span>Provider P95 latency</span>
                      <strong>
                        {formatDuration(selectedRun.p95_provider_attempt_ms)}
                      </strong>
                    </div>
                  </div>
                </article>

                <article className="evaluation-panel">
                  <div className="evaluation-panel-heading">
                    <div>
                      <h3>Reliability checks</h3>
                      <p>Temporal and evidence consistency</p>
                    </div>
                  </div>

                  <div className="evaluation-stat-list">
                    <div>
                      <span>Gold evidence citation coverage</span>
                      <strong>
                        {formatPercent(selectedRun.gold_evidence_citation_coverage)}
                      </strong>
                    </div>

                    <div>
                      <span>Stale evidence cases</span>
                      <strong>
                        {formatPercent(selectedRun.stale_evidence_case_rate)}
                      </strong>
                    </div>

                    <div>
                      <span>Future revision leakage</span>
                      <strong>
                        {formatPercent(selectedRun.future_revision_leakage_rate)}
                      </strong>
                    </div>

                    <div>
                      <span>Temporal violations</span>
                      <strong>
                        {formatPercent(selectedRun.temporal_violation_case_rate)}
                      </strong>
                    </div>
                  </div>
                </article>
              </div>

              <article className="evaluation-panel provider-panel">
                <div className="evaluation-panel-heading">
                  <div>
                    <h3>Provider performance</h3>
                    <p>Generation provider attempt statistics</p>
                  </div>
                </div>

                {providerEntries.length === 0 ? (
                  <p className="evaluation-muted">
                    No provider attempt information is available for this run.
                  </p>
                ) : (
                  <div className="evaluation-table-wrapper">
                    <table className="evaluation-table">
                      <thead>
                        <tr>
                          <th>Provider</th>
                          <th>Attempts</th>
                          <th>Successful</th>
                          <th>Failed</th>
                          <th>Success rate</th>
                          <th>Average latency</th>
                        </tr>
                      </thead>

                      <tbody>
                        {providerEntries.map(([name, metrics]) => (
                          <tr key={name}>
                            <td className="provider-name">{name}</td>
                            <td>{metrics.attempt_count}</td>
                            <td>{metrics.success_count}</td>
                            <td>{metrics.failure_count}</td>
                            <td>{formatPercent(metrics.success_rate)}</td>
                            <td>
                              {formatDuration(metrics.average_duration_ms)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </article>

              <article className="evaluation-panel cases-panel">
                <div className="evaluation-panel-heading">
                  <div>
                    <h3>Benchmark cases</h3>
                    <p>
                      Individual results for the selected benchmark run.
                    </p>
                  </div>
                  <span className="evaluation-case-count">
                    {selectedRun.cases.length}{" "}
                    {selectedRun.cases.length === 1 ? "case" : "cases"}
                  </span>
                </div>

                <div className="evaluation-cases-list">
                  {selectedRun.cases.map((item) => (
                    <div className="evaluation-case" key={item.case_id}>
                      <div className="evaluation-case-top">
                        <div>
                          <strong>{item.case_id}</strong>
                          <span className={`evaluation-status status-${item.case_status ?? item.generation_status}`}>
                            {formatStatus(item.case_status ?? item.generation_status)}
                          </span>
                        </div>

                        <span className="evaluation-case-result">
                          {answerResult(item)}
                        </span>
                      </div>

                      <div className="evaluation-case-metrics">
                        <span>
                          Recall: {formatPercent(item.recall_at_k)}
                        </span>

                        <span>
                          Precision: {formatPercent(item.precision_at_k)}
                        </span>

                        <span>
                          Citation: {item.gold_evidence_citation_covered == null
                            ? "N/A"
                            : item.gold_evidence_citation_covered
                              ? "Covered"
                              : "Not covered"}
                        </span>

                        <span>
                          Duration: {formatDuration(item.total_ms)}
                        </span>
                      </div>

                      {(item.diagnostics ?? []).length > 0 && (
                        <div className="evaluation-case-diagnostics">
                          {(item.diagnostics ?? []).map((diagnostic) => (
                            <div className="evaluation-case-diagnostic" key={diagnostic.code}>
                              <strong>{diagnostic.code}</strong>
                              <span>{diagnostic.message}</span>
                            </div>
                          ))}
                        </div>
                      )}

                      {(item.provider_attempts ?? []).length > 0 && (
                        <div className="evaluation-provider-attempts">
                          {(item.provider_attempts ?? []).map((attempt, index) => (
                            <div
                              className="evaluation-provider-attempt"
                              key={`${attempt.provider}-${index}`}
                            >
                              <span>
                                {attempt.provider} · {attempt.model ?? "Unknown model"}
                              </span>

                              <span className={
                                attempt.status === "success"
                                  ? "attempt-success"
                                  : "attempt-failed"
                              }>
                                {attempt.status}
                              </span>

                              {attempt.error_category && (
                                <span className="attempt-error">
                                  {attempt.error_category}
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </article>
            </>
          )}
        </section>
      )}

      {!loadingRuns && runs.length > 0 && (
        <p className="evaluation-disclaimer">
          Metrics are calculated per benchmark run. Runs with different
          datasets, systems or configurations should not be treated as
          directly comparable.
        </p>
      )}
    </div>
  );
}

export default EvaluationsPage;
