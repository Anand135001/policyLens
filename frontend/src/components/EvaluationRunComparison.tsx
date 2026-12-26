import { useEffect, useMemo, useState } from "react";
import { AlertCircle, ArrowDown, ArrowUp, GitCompareArrows, Minus } from "lucide-react";

import {
  getEvaluation,
  type EvaluationCase,
  type EvaluationDiagnostic,
  type EvaluationRunDetail,
  type EvaluationRunSummary,
} from "../lib/api";

interface EvaluationRunComparisonProps {
  runs: EvaluationRunSummary[];
}

type MetricKey =
  | "recall_at_k"
  | "precision_at_k"
  | "mrr"
  | "expected_answer_accuracy"
  | "end_to_end_answer_success_rate"
  | "generation_success_rate"
  | "provider_success_rate"
  | "gold_evidence_citation_coverage"
  | "stale_evidence_case_rate"
  | "future_revision_leakage_rate"
  | "temporal_violation_case_rate"
  | "abstention_accuracy"
  | "expected_fact_micro_coverage"
  | "average_provider_attempt_ms"
  | "p95_provider_attempt_ms"
  | "average_retrieval_ms"
  | "average_generation_ms"
  | "average_total_ms";

interface MetricDefinition {
  key: MetricKey;
  label: string;
  direction: "higher" | "lower";
  format: "percent" | "number" | "duration";
}

interface CaseComparison {
  caseId: string;
  baseline: EvaluationCase | undefined;
  comparison: EvaluationCase | undefined;
  change: "added" | "removed" | "regressed" | "improved" | "changed" | "unchanged";
  newDiagnostics: EvaluationDiagnostic[];
  resolvedDiagnostics: EvaluationDiagnostic[];
}

const METRICS: MetricDefinition[] = [
  { key: "recall_at_k", label: "Recall@K", direction: "higher", format: "percent" },
  { key: "precision_at_k", label: "Precision@K", direction: "higher", format: "percent" },
  { key: "mrr", label: "Mean reciprocal rank", direction: "higher", format: "number" },
  { key: "expected_answer_accuracy", label: "Expected answer accuracy", direction: "higher", format: "percent" },
  { key: "end_to_end_answer_success_rate", label: "End-to-end answer success", direction: "higher", format: "percent" },
  { key: "generation_success_rate", label: "Generation success rate", direction: "higher", format: "percent" },
  { key: "provider_success_rate", label: "Provider success rate", direction: "higher", format: "percent" },
  { key: "gold_evidence_citation_coverage", label: "Gold-evidence citation coverage", direction: "higher", format: "percent" },
  { key: "stale_evidence_case_rate", label: "Stale-evidence case rate", direction: "lower", format: "percent" },
  { key: "future_revision_leakage_rate", label: "Future-revision leakage", direction: "lower", format: "percent" },
  { key: "temporal_violation_case_rate", label: "Temporal-violation rate", direction: "lower", format: "percent" },
  { key: "abstention_accuracy", label: "Abstention accuracy", direction: "higher", format: "percent" },
  { key: "expected_fact_micro_coverage", label: "Expected-fact coverage", direction: "higher", format: "percent" },
  { key: "average_provider_attempt_ms", label: "Average provider latency", direction: "lower", format: "duration" },
  { key: "p95_provider_attempt_ms", label: "Provider P95 latency", direction: "lower", format: "duration" },
  { key: "average_retrieval_ms", label: "Average retrieval time", direction: "lower", format: "duration" },
  { key: "average_generation_ms", label: "Average generation time", direction: "lower", format: "duration" },
  { key: "average_total_ms", label: "Average total time", direction: "lower", format: "duration" },
];

function formatMetric(value: number | null | undefined, format: MetricDefinition["format"]) {
  if (value == null || !Number.isFinite(value)) return "N/A";
  if (format === "percent") return (value * 100).toFixed(1) + "%";
  if (format === "duration") {
    return value >= 1000 ? (value / 1000).toFixed(2) + " s" : value.toFixed(2) + " ms";
  }
  return value.toFixed(2);
}

function formatDelta(
  delta: number | null,
  format: MetricDefinition["format"],
) {
  if (delta == null || !Number.isFinite(delta)) return "N/A";
  const sign = delta > 0 ? "+" : delta < 0 ? "−" : "";
  if (format === "percent") return sign + Math.abs(delta * 100).toFixed(1) + " pp";
  if (format === "duration") {
    const absolute = Math.abs(delta);
    return sign + (absolute >= 1000
      ? (absolute / 1000).toFixed(2) + " s"
      : absolute.toFixed(2) + " ms");
  }
  return sign + Math.abs(delta).toFixed(2);
}

function runLabel(run: EvaluationRunSummary) {
  return run.run_id + " · " + run.system + " · Top K " + run.top_k;
}

function statusCounts(run: EvaluationRunDetail) {
  const counts = run.case_status_counts;
  if (!counts) return "Outcome data unavailable";
  return (counts.passed ?? 0) + " passed · " + (counts.failed ?? 0) + " failed";
}

function getCaseStatus(item: EvaluationCase | undefined) {
  return item?.case_status ?? "unknown";
}

function diagnosticKey(item: EvaluationDiagnostic) {
  return item.code + ":" + item.message;
}

function getCaseChange(
  baseline: EvaluationCase | undefined,
  comparison: EvaluationCase | undefined,
): CaseComparison["change"] {
  if (!baseline && comparison) return "added";
  if (baseline && !comparison) return "removed";
  if (!baseline || !comparison) return "unchanged";

  const before = getCaseStatus(baseline);
  const after = getCaseStatus(comparison);
  if (before === "passed" && after === "failed") return "regressed";
  if (before === "failed" && after === "passed") return "improved";
  if (before !== after) return "changed";

  const beforeDiagnostics = new Set((baseline.diagnostics ?? []).map(diagnosticKey));
  const afterDiagnostics = new Set((comparison.diagnostics ?? []).map(diagnosticKey));
  const beforeVersions = [...(baseline.version_comparison?.retrieved_version_keys ?? [])].sort();
  const afterVersions = [...(comparison.version_comparison?.retrieved_version_keys ?? [])].sort();
  const beforeEvidence = [...(baseline.evidence_comparison?.retrieved_evidence_ids ?? [])].sort();
  const afterEvidence = [...(comparison.evidence_comparison?.retrieved_evidence_ids ?? [])].sort();

  if (
    [...afterDiagnostics].some((key) => !beforeDiagnostics.has(key)) ||
    [...beforeDiagnostics].some((key) => !afterDiagnostics.has(key)) ||
    JSON.stringify(beforeVersions) !== JSON.stringify(afterVersions) ||
    JSON.stringify(beforeEvidence) !== JSON.stringify(afterEvidence) ||
    baseline.answer_comparison?.generated_answer !== comparison.answer_comparison?.generated_answer ||
    baseline.generation?.answer !== comparison.generation?.answer ||
    baseline.generation_status !== comparison.generation_status ||
    baseline.expected_answer_match !== comparison.expected_answer_match ||
    baseline.gold_evidence_citation_covered !== comparison.gold_evidence_citation_covered
  ) {
    return "changed";
  }

  return "unchanged";
}

function getVersionLabels(item: EvaluationCase | undefined) {
  if (!item?.version_comparison) return "Not available";
  const versions = item.version_comparison.retrieved_versions ?? [];
  if (versions.length > 0) {
    return versions.map((version) =>
      version.version_label || version.version_key
    ).join(", ");
  }
  const keys = item.version_comparison.retrieved_version_keys ?? [];
  return keys.length > 0 ? keys.join(", ") : "No version retrieved";
}

function formatEvidenceIds(values: string[] | undefined) {
  return values && values.length > 0 ? values.join(", ") : "None";
}

function getExpectedVersions(item: EvaluationCase | undefined) {
  const keys = item?.version_comparison?.expected_version_keys ?? [];
  return keys.length > 0 ? keys.join(", ") : "None annotated";
}

function getEvidenceIds(item: EvaluationCase | undefined) {
  return item?.evidence_comparison?.retrieved_evidence_ids ?? [];
}

function getExpectedEvidenceIds(item: EvaluationCase | undefined) {
  return item?.evidence_comparison?.expected_gold_evidence_ids ?? [];
}

function getAnswer(item: EvaluationCase | undefined) {
  return item?.answer_comparison?.generated_answer ??
    item?.generation?.answer ??
    "No generated answer";
}

function getExpectedAnswer(item: EvaluationCase | undefined) {
  return item?.answer_comparison?.expected_answer ?? "No expected answer";
}

function CaseChangeCard({ item }: { item: CaseComparison }) {
  const isChanged = item.change !== "unchanged";
  const diagnosticsChanged = item.newDiagnostics.length > 0 || item.resolvedDiagnostics.length > 0;

  return (
    <article className={"run-compare-case" + (isChanged ? " is-changed" : "")}>
      <div className="run-compare-case-heading">
        <div>
          <strong>{item.caseId}</strong>
          <span className={"run-compare-change change-" + item.change}>
            {item.change.replaceAll("_", " ")}
          </span>
        </div>
        <span className="run-compare-status-pair">
          {getCaseStatus(item.baseline)} <span aria-hidden="true">→</span> {getCaseStatus(item.comparison)}
        </span>
      </div>

      <div className="run-compare-case-grid">
        <div>
          <span className="run-compare-label">Expected version</span>
          <strong>{getExpectedVersions(item.comparison ?? item.baseline)}</strong>
        </div>
        <div>
          <span className="run-compare-label">Baseline retrieved version</span>
          <strong>{getVersionLabels(item.baseline)}</strong>
        </div>
        <div>
          <span className="run-compare-label">Comparison retrieved version</span>
          <strong>{getVersionLabels(item.comparison)}</strong>
        </div>
        <div>
          <span className="run-compare-label">Expected gold evidence</span>
          <strong>{formatEvidenceIds(getExpectedEvidenceIds(item.comparison ?? item.baseline))}</strong>
        </div>
        <div>
          <span className="run-compare-label">Baseline retrieved evidence</span>
          <strong>{formatEvidenceIds(getEvidenceIds(item.baseline))}</strong>
        </div>
        <div>
          <span className="run-compare-label">Comparison retrieved evidence</span>
          <strong>{formatEvidenceIds(getEvidenceIds(item.comparison))}</strong>
        </div>
        <div>
          <span className="run-compare-label">Expected answer</span>
          <strong>{getExpectedAnswer(item.comparison ?? item.baseline)}</strong>
        </div>
        <div>
          <span className="run-compare-label">Baseline generated answer</span>
          <strong>{getAnswer(item.baseline)}</strong>
        </div>
        <div>
          <span className="run-compare-label">Comparison generated answer</span>
          <strong>{getAnswer(item.comparison)}</strong>
        </div>
      </div>

      {diagnosticsChanged && (
        <div className="run-compare-diagnostic-diff">
          {item.newDiagnostics.length > 0 && (
            <div>
              <span className="run-compare-label">New diagnostics</span>
              {item.newDiagnostics.map((diagnostic) => (
                <p className="run-compare-diagnostic is-new" key={diagnostic.code}>
                  <strong>{diagnostic.code}</strong>
                  <span>{diagnostic.message}</span>
                </p>
              ))}
            </div>
          )}
          {item.resolvedDiagnostics.length > 0 && (
            <div>
              <span className="run-compare-label">Resolved diagnostics</span>
              {item.resolvedDiagnostics.map((diagnostic) => (
                <p className="run-compare-diagnostic is-resolved" key={diagnostic.code}>
                  <strong>{diagnostic.code}</strong>
                  <span>{diagnostic.message}</span>
                </p>
              ))}
            </div>
          )}
        </div>
      )}

      {!diagnosticsChanged && !isChanged && (
        <p className="run-compare-unchanged">No case-status or diagnostic changes.</p>
      )}
    </article>
  );
}

function EvaluationRunComparison({ runs }: EvaluationRunComparisonProps) {
  const [baselineId, setBaselineId] = useState("");
  const [comparisonId, setComparisonId] = useState("");
  const [baseline, setBaseline] = useState<EvaluationRunDetail | null>(null);
  const [comparison, setComparison] = useState<EvaluationRunDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (runs.length < 2) {
      setBaselineId("");
      setComparisonId("");
      setBaseline(null);
      setComparison(null);
      return;
    }

    setBaselineId((current) =>
      current && runs.some((run) => run.run_id === current)
        ? current
        : runs[1].run_id
    );
    setComparisonId((current) =>
      current && runs.some((run) => run.run_id === current) && current !== baselineId
        ? current
        : runs.find((run) => run.run_id !== baselineId)?.run_id ?? runs[0].run_id
    );
  }, [runs, baselineId]);

  const canCompare = runs.length >= 2 && baselineId && comparisonId && baselineId !== comparisonId;

  async function handleCompare() {
    if (!canCompare) return;
    setLoading(true);
    setError(null);
    setBaseline(null);
    setComparison(null);

    try {
      const [baselineResult, comparisonResult] = await Promise.all([
        getEvaluation(baselineId),
        getEvaluation(comparisonId),
      ]);
      setBaseline(baselineResult);
      setComparison(comparisonResult);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to compare these evaluation runs.");
    } finally {
      setLoading(false);
    }
  }

  const caseComparisons = useMemo<CaseComparison[]>(() => {
    if (!baseline || !comparison) return [];
    const baselineCases = new Map(baseline.cases.map((item) => [item.case_id, item]));
    const comparisonCases = new Map(comparison.cases.map((item) => [item.case_id, item]));
    const caseIds = [...new Set([...baselineCases.keys(), ...comparisonCases.keys()])].sort();

    return caseIds.map((caseId) => {
      const before = baselineCases.get(caseId);
      const after = comparisonCases.get(caseId);
      const beforeDiagnostics = before?.diagnostics ?? [];
      const afterDiagnostics = after?.diagnostics ?? [];
      const beforeCodes = new Set(beforeDiagnostics.map(diagnosticKey));
      const afterCodes = new Set(afterDiagnostics.map(diagnosticKey));

      return {
        caseId,
        baseline: before,
        comparison: after,
        change: getCaseChange(before, after),
        newDiagnostics: afterDiagnostics.filter((item) => !beforeCodes.has(diagnosticKey(item))),
        resolvedDiagnostics: beforeDiagnostics.filter((item) => !afterCodes.has(diagnosticKey(item))),
      };
    });
  }, [baseline, comparison]);

  const comparisonWarnings = useMemo(() => {
    if (!baseline || !comparison) return [];
    const warnings: string[] = [];
    if (baseline.system !== comparison.system) {
      warnings.push("The runs use different system names.");
    }
    if (baseline.top_k !== comparison.top_k) {
      warnings.push("Top K differs between runs, so retrieval metrics may not be directly comparable.");
    }
    if (baseline.retrieval_only !== comparison.retrieval_only) {
      warnings.push("One run is retrieval-only and the other includes generation.");
    }

    const baselineIds = new Set(baseline.cases.map((item) => item.case_id));
    const comparisonIds = new Set(comparison.cases.map((item) => item.case_id));
    const shared = [...baselineIds].filter((id) => comparisonIds.has(id)).length;
    if (shared !== baselineIds.size || shared !== comparisonIds.size) {
      warnings.push(
        "The runs do not contain identical case sets (" + shared + " shared cases). Case-level changes are shown only where a matching case ID exists."
      );
    }

    const baselineById = new Map(baseline.cases.map((item) => [item.case_id, item]));
    const annotationsChanged = comparison.cases.some((item) => {
      const previous = baselineById.get(item.case_id);
      if (!previous) return false;
      const previousVersions = [...(previous.version_comparison?.expected_version_keys ?? [])].sort();
      const currentVersions = [...(item.version_comparison?.expected_version_keys ?? [])].sort();
      const previousEvidence = [...(previous.evidence_comparison?.expected_gold_evidence_ids ?? [])].sort();
      const currentEvidence = [...(item.evidence_comparison?.expected_gold_evidence_ids ?? [])].sort();

      return previous.question !== item.question ||
        previous.as_of_date !== item.as_of_date ||
        previous.answerable !== item.answerable ||
        previous.expected_answer !== item.expected_answer ||
        JSON.stringify(previousVersions) !== JSON.stringify(currentVersions) ||
        JSON.stringify(previousEvidence) !== JSON.stringify(currentEvidence);
    });
    if (annotationsChanged) {
      warnings.push(
        "At least one shared case ID has different question text or benchmark annotations. Metric changes may reflect a changed benchmark as well as a changed RAG system."
      );
    }

    return warnings;
  }, [baseline, comparison]);

  const caseChangeCounts = useMemo(() => ({
    regressed: caseComparisons.filter((item) => item.change === "regressed").length,
    improved: caseComparisons.filter((item) => item.change === "improved").length,
    changed: caseComparisons.filter((item) => item.change === "changed").length,
    added: caseComparisons.filter((item) => item.change === "added").length,
    removed: caseComparisons.filter((item) => item.change === "removed").length,
    unchanged: caseComparisons.filter((item) => item.change === "unchanged").length,
  }), [caseComparisons]);

  const diagnosticChanges = useMemo(() => {
    if (!baseline || !comparison) return [];
    const codes = new Set([
      ...Object.keys(baseline.diagnostic_counts ?? {}),
      ...Object.keys(comparison.diagnostic_counts ?? {}),
    ]);
    return [...codes].sort().map((code) => ({
      code,
      before: baseline.diagnostic_counts?.[code] ?? 0,
      after: comparison.diagnostic_counts?.[code] ?? 0,
    })).filter((item) => item.before !== item.after);
  }, [baseline, comparison]);

  return (
    <section className="evaluation-section run-comparison-section">
      <div className="evaluation-section-heading">
        <div>
          <div className="eyebrow">RUN-TO-RUN ANALYSIS</div>
          <h2>Compare evaluation runs</h2>
          <p>Compare saved reports to identify metric changes, case regressions, and diagnostic changes.</p>
        </div>
        <div className="run-compare-heading-icon"><GitCompareArrows size={20} /></div>
      </div>

      {runs.length < 2 ? (
        <div className="evaluation-empty">
          <GitCompareArrows size={24} />
          <h3>Two scored runs are needed</h3>
          <p>Complete at least two evaluations to compare their results.</p>
        </div>
      ) : (
        <>
          <div className="run-compare-controls">
            <label className="run-compare-field">
              <span>Baseline run</span>
              <select
                value={baselineId}
                onChange={(event) => {
                  setBaselineId(event.target.value);
                  setBaseline(null);
                  setComparison(null);
                  setError(null);
                }}
              >
                {runs.map((run) => (
                  <option key={run.run_id} value={run.run_id}>{runLabel(run)}</option>
                ))}
              </select>
            </label>
            <label className="run-compare-field">
              <span>Comparison run</span>
              <select
                value={comparisonId}
                onChange={(event) => {
                  setComparisonId(event.target.value);
                  setBaseline(null);
                  setComparison(null);
                  setError(null);
                }}
              >
                {runs.map((run) => (
                  <option key={run.run_id} value={run.run_id}>{runLabel(run)}</option>
                ))}
              </select>
            </label>
            <button
              className="external-primary-button run-compare-button"
              type="button"
              onClick={() => void handleCompare()}
              disabled={!canCompare || loading}
            >
              <GitCompareArrows size={15} />
              {loading ? "Comparing..." : "Compare runs"}
            </button>
          </div>

          {baselineId === comparisonId && (
            <p className="run-compare-inline-note">Choose two different runs to compare.</p>
          )}
          {error && (
            <div className="evaluation-error">
              <AlertCircle size={17} />
              <span>{error}</span>
            </div>
          )}
          {loading && <div className="evaluation-empty">Loading both saved evaluation reports...</div>}

          {baseline && comparison && !loading && (
            <div className="run-compare-results">
              <div className="run-compare-run-summary">
                <div>
                  <span className="run-compare-label">Baseline · {baseline.run_id}</span>
                  <strong>{statusCounts(baseline)}</strong>
                </div>
                <div>
                  <span className="run-compare-label">Comparison · {comparison.run_id}</span>
                  <strong>{statusCounts(comparison)}</strong>
                </div>
              </div>

              {comparisonWarnings.length > 0 && (
                <div className="run-compare-warnings">
                  <strong>Comparability notes</strong>
                  {comparisonWarnings.map((warning) => <p key={warning}>{warning}</p>)}
                </div>
              )}

              <div className="run-compare-change-summary">
                <div>
                  <strong className="change-value-regressed">{caseChangeCounts.regressed}</strong>
                  <span>Regressed</span>
                </div>
                <div>
                  <strong className="change-value-improved">{caseChangeCounts.improved}</strong>
                  <span>Improved</span>
                </div>
                <div>
                  <strong>{caseChangeCounts.changed}</strong>
                  <span>Other changes</span>
                </div>
                <div>
                  <strong>{caseChangeCounts.unchanged}</strong>
                  <span>Unchanged</span>
                </div>
                <div>
                  <strong>{caseChangeCounts.added + caseChangeCounts.removed}</strong>
                  <span>Added / removed</span>
                </div>
              </div>

              <article className="evaluation-panel run-compare-panel">
                <div className="evaluation-panel-heading">
                  <div>
                    <h3>Metric changes</h3>
                    <p>Delta is comparison run minus baseline. Percentage metrics use percentage points.</p>
                  </div>
                </div>
                <div className="evaluation-table-wrapper">
                  <table className="evaluation-table run-compare-metrics-table">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th>Baseline</th>
                        <th>Comparison</th>
                        <th>Change</th>
                        <th>Trend</th>
                      </tr>
                    </thead>
                    <tbody>
                      {METRICS.map((metric) => {
                        const before = baseline[metric.key] as number | null;
                        const after = comparison[metric.key] as number | null;
                        const delta = before == null || after == null ? null : after - before;
                        const unavailable = delta == null;
                        const neutral = !unavailable && Math.abs(delta) < 0.000001;
                        const improved = !unavailable && !neutral && (
                          (metric.direction === "higher" && delta > 0) ||
                          (metric.direction === "lower" && delta < 0)
                        );
                        const trend = unavailable
                          ? "unavailable"
                          : neutral
                            ? "unchanged"
                            : improved
                              ? "improved"
                              : "regressed";
                        return (
                          <tr key={metric.key}>
                            <td>{metric.label}</td>
                            <td>{formatMetric(before, metric.format)}</td>
                            <td>{formatMetric(after, metric.format)}</td>
                            <td>{formatDelta(delta, metric.format)}</td>
                            <td>
                              <span className={"run-compare-trend trend-" + trend}>
                                {trend === "improved" ? <ArrowUp size={12} /> : trend === "regressed" ? <ArrowDown size={12} /> : <Minus size={12} />}
                                {trend === "unchanged" ? "No change" : trend === "unavailable" ? "N/A" : trend}
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </article>

              <article className="evaluation-panel run-compare-panel">
                <div className="evaluation-panel-heading">
                  <div>
                    <h3>Diagnostic changes</h3>
                    <p>Counts of diagnostic codes in each scored report.</p>
                  </div>
                </div>
                {diagnosticChanges.length === 0 ? (
                  <p className="evaluation-muted">No diagnostic-count changes between these runs.</p>
                ) : (
                  <div className="run-compare-diagnostic-counts">
                    {diagnosticChanges.map((item) => (
                      <div key={item.code}>
                        <strong>{item.code}</strong>
                        <span>{item.before} → {item.after}</span>
                      </div>
                    ))}
                  </div>
                )}
              </article>

              <article className="evaluation-panel run-compare-panel">
                <div className="evaluation-panel-heading">
                  <div>
                    <h3>Case-by-case changes</h3>
                    <p>Cases are matched by case ID. New diagnostics are shown below each affected case.</p>
                  </div>
                  <span className="evaluation-case-count">{caseComparisons.length} cases compared</span>
                </div>
                <div className="run-compare-case-list">
                  {caseComparisons.map((item) => <CaseChangeCard key={item.caseId} item={item} />)}
                </div>
              </article>
            </div>
          )}
        </>
      )}
    </section>
  );
}

export default EvaluationRunComparison;
