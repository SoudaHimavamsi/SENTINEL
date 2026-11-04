/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
  UserCheck,
  Cpu,
  Layers,
  Database,
  ShieldAlert,
  Info,
  Clock,
  Send,
  RefreshCw,
  AlertCircle,
} from 'lucide-react';
import { BackendReviewCase, HITLAction, HITLDiagnosis, SensorId } from '../types/sentinel';
import { SENSOR_METADATA, SENSOR_LIST } from '../services/verifiedBenchmark';
import { sentinelApi } from '../services/sentinelApi';

interface HumanReviewPanelProps {
  cases: BackendReviewCase[];
  onResolveCase: (
    caseId: string,
    action: HITLAction,
    overrideDiagnosis?: HITLDiagnosis,
    resolution?: string
  ) => Promise<{ success: boolean; message: string }>;
  onRefreshReviews: () => Promise<void>;
  isLoading: boolean;
  isBackendConnected: boolean;
  preferredCaseId?: string | null;
}

export const HumanReviewPanel: React.FC<HumanReviewPanelProps> = ({
  cases,
  onResolveCase,
  onRefreshReviews,
  isLoading,
  isBackendConnected,
  preferredCaseId,
}) => {
  const [selectedCaseId, setSelectedCaseId] = useState<string>('');
  const [overrideDiagnosis, setOverrideDiagnosis] = useState<HITLDiagnosis>('NORMAL');
  const [resolutionText, setResolutionText] = useState<string>('');
  const [isOverrideOpen, setIsOverrideOpen] = useState<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isAskingTiebreaker, setIsAskingTiebreaker] = useState<boolean>(false);
  const [feedback, setFeedback] = useState<{ text: string; type: 'success' | 'error' | 'info' } | null>(null);

  useEffect(() => {
    if (preferredCaseId && cases.some((item) => (item.case_id || item.id) === preferredCaseId)) {
      setSelectedCaseId(preferredCaseId);
    }
  }, [preferredCaseId, cases]);

  // Active case selection
  const activeCase =
    cases.find((c) => (c.case_id || c.id) === selectedCaseId) ||
    cases[0] ||
    null;

  const handleAction = async (action: HITLAction) => {
    if (!activeCase) return;
    const caseId = activeCase.case_id || activeCase.id;

    if (action === 'OVERRIDE' && !isOverrideOpen) {
      setIsOverrideOpen(true);
      return;
    }

    if (action === 'OVERRIDE' && !resolutionText.trim()) {
      setFeedback({
        text: 'Validation error: A non-empty diagnostic resolution/rationale is required for an OVERRIDE.',
        type: 'error',
      });
      return;
    }

    setIsSubmitting(true);
    setFeedback(null);

    try {
      const result = await onResolveCase(
        caseId,
        action,
        action === 'OVERRIDE' ? overrideDiagnosis : undefined,
        action === 'OVERRIDE' ? resolutionText.trim() : (action === 'APPROVE' ? 'Approved by operator' : 'Escalated by operator')
      );

      setFeedback({ text: result.message, type: 'success' });
      setIsOverrideOpen(false);
      setResolutionText('');
    } catch (err: any) {
      setFeedback({
        text: `Server resolution failed: ${err.message || 'Unknown error'}`,
        type: 'error',
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleAskTiebreaker = async () => {
    if (!activeCase) return;
    const caseId = activeCase.case_id || activeCase.id;
    setIsAskingTiebreaker(true);
    setFeedback(null);
    try {
      await sentinelApi.askTiebreaker(caseId);
      await onRefreshReviews();
      setFeedback({ text: 'Tiebreaker recommendation attached to this case.', type: 'success' });
    } catch (err: any) {
      setFeedback({
        text: `Tiebreaker request failed: ${err.message || 'Unknown error'}`,
        type: 'error',
      });
    } finally {
      setIsAskingTiebreaker(false);
    }
  };

  const pendingCount = cases.filter((c) => ['PENDING', 'AWAITING_REVIEW'].includes(String(c.status).toUpperCase())).length;

  return (
    <div className="space-y-6">
      {/* Top Banner Notice */}
      <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 shadow-md">
        <div>
          <div className="flex items-center gap-2">
            <UserCheck className="w-4 h-4 text-amber-400" />
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              Human-in-the-Loop (HITL) Review Console
            </h2>
            <span className="text-xs px-2 py-0.5 rounded bg-amber-500/10 text-amber-300 border border-amber-500/20 font-mono">
              {pendingCount} Pending Case{pendingCount === 1 ? '' : 's'}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            When Temporal CNN and Isolation Forest disagree, the operator can request fault-memory retrieval and a Groq Tiebreaker recommendation. Reviews are stored in-memory on the backend.
          </p>
        </div>

        <div className="flex items-center gap-2 self-end sm:self-auto">
          <button
            onClick={onRefreshReviews}
            disabled={isLoading || !isBackendConnected}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white text-xs font-medium transition-colors disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin text-blue-400' : ''}`} />
            <span>Refresh Queue</span>
          </button>
        </div>
      </div>

      {/* Backend Disconnected Notice */}
      {!isBackendConnected && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-start gap-3">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold block">FastAPI Backend Disconnected</span>
            <span className="text-rose-200/90 mt-0.5 block">
              The Human Review panel connects to <code className="bg-black/30 px-1 py-0.5 rounded font-mono">GET /api/reviews</code> and <code className="bg-black/30 px-1 py-0.5 rounded font-mono">POST /api/reviews/&#123;case_id&#125;/resolve</code>.
              Ensure your backend is running at <code className="bg-black/30 px-1 py-0.5 rounded font-mono">http://127.0.0.1:8000</code>.
            </span>
          </div>
        </div>
      )}

      {/* Action / Error Feedback Message */}
      {feedback && (
        <div
          className={`p-3.5 rounded-xl border text-xs flex items-center justify-between ${
            feedback.type === 'success'
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
              : feedback.type === 'error'
              ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
              : 'bg-blue-500/10 border-blue-500/30 text-blue-200'
          }`}
        >
          <div className="flex items-center gap-2">
            {feedback.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            ) : feedback.type === 'error' ? (
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            ) : (
              <Info className="w-4 h-4 text-blue-400 shrink-0" />
            )}
            <span>{feedback.text}</span>
          </div>
          <button
            onClick={() => setFeedback(null)}
            className="text-slate-400 hover:text-white text-xs ml-4"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Empty State when no cases */}
      {cases.length === 0 ? (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-12 text-center shadow-md">
          <div className="flex flex-col items-center justify-center text-slate-400 max-w-md mx-auto">
            <CheckCircle2 className="w-12 h-12 text-emerald-500/40 mb-3" />
            <h3 className="text-base font-bold text-white">No Disagreements in Queue</h3>
            <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
              Either the detectors reached full consensus on all processed windows, or stream replay has not encountered a conflict yet.
              When a disagreement occurs during a run, it will automatically populate here.
            </p>
            <div className="mt-4 text-[11px] font-mono text-slate-400 bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800">
              Endpoint: /api/reviews (in-memory review buffer)
            </div>
          </div>
        </div>
      ) : (
        /* Main 2-Column Split: Case Queue & Inspector */
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column: Disagreement Cases Queue (4 cols) */}
          <div className="lg:col-span-4 bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-md">
            <div className="flex items-center justify-between pb-3 mb-3 border-b border-slate-800">
              <h3 className="text-xs font-bold text-white uppercase tracking-wider">
                Disagreement Queue
              </h3>
              <span className="text-[11px] font-mono text-slate-400">
                {cases.length} Total
              </span>
            </div>

            <div className="space-y-2.5 max-h-[600px] overflow-y-auto pr-1">
              {cases.map((c) => {
                const caseId = c.case_id || c.id;
                const isSelected = caseId === (activeCase?.case_id || activeCase?.id);

                return (
                  <button
                    key={caseId}
                    onClick={() => {
                      setSelectedCaseId(caseId);
                      setIsOverrideOpen(false);
                      setFeedback(null);
                    }}
                    className={`w-full text-left p-3 rounded-lg border transition-all ${
                      isSelected
                        ? 'bg-slate-800 border-blue-500 shadow-xs'
                        : 'bg-slate-950/60 border-slate-800/80 hover:bg-slate-800/50 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-bold text-white">
                        {caseId}
                      </span>
                      <span
                        className={`text-[10px] font-mono px-2 py-0.5 rounded font-medium border ${
                          c.status === 'PENDING'
                            ? 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                            : c.status === 'APPROVED'
                            ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                            : c.status === 'OVERRIDDEN'
                            ? 'bg-blue-500/10 text-blue-300 border-blue-500/30'
                            : 'bg-rose-500/10 text-rose-400 border-rose-500/30'
                        }`}
                      >
                        {c.status}
                      </span>
                    </div>

                    <div className="text-[11px] text-slate-400 mt-1 flex items-center justify-between">
                      <span>Window #{c.window_index}</span>
                      <span className="font-mono">{c.timestamp ? c.timestamp.slice(11) : '--'}</span>
                    </div>

                    {/* Detector Conflict readout */}
                    <div className="mt-2.5 pt-2 border-t border-slate-800/60 flex items-center justify-between text-[10px] font-mono">
                      <span className={c.cnn_prediction === 1 ? 'text-rose-400' : 'text-emerald-400'}>
                        CNN: {c.cnn_prediction === 1 ? 'ANOMALY' : 'NORMAL'}
                      </span>
                      <span className="text-slate-600">vs</span>
                      <span className={c.if_prediction === 1 ? 'text-rose-400' : 'text-emerald-400'}>
                        IF: {c.if_prediction === 1 ? 'ANOMALY' : 'NORMAL'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right Column: Active Case Inspector & Resolution Form (8 cols) */}
          {activeCase && (
            <div className="lg:col-span-8 space-y-6">
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-md">
                {/* Header */}
                <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-4 border-b border-slate-800 gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-sm font-bold text-white">
                        Case ID: {activeCase.case_id || activeCase.id}
                      </span>
                      <span
                        className={`text-[10px] font-mono px-2 py-0.5 rounded font-medium border ${
                          activeCase.status === 'PENDING'
                            ? 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                            : 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                        }`}
                      >
                        {activeCase.status}
                      </span>
                    </div>
                    <div className="text-xs text-slate-400 mt-1">
                      Experiment: <span className="text-slate-200 font-mono">{activeCase.experiment}</span> · Window: <span className="text-slate-200 font-mono">#{activeCase.window_index}</span> · Timestamp: <span className="text-slate-200 font-mono">{activeCase.timestamp || '--'}</span>
                    </div>
                  </div>

                  {activeCase.resolved_at && (
                    <div className="text-xs text-slate-400 flex items-center gap-1 font-mono">
                      <Clock className="w-3.5 h-3.5 text-slate-400" />
                      <span>Resolved at {activeCase.resolved_at}</span>
                    </div>
                  )}
                </div>

                {/* 1. Conflicting Detector Evidence */}
                <div className="mt-4">
                  <h4 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
                    1. Conflicting Detector Evidence
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {/* CNN Evidence */}
                    <div className="p-3.5 rounded-lg bg-slate-950 border border-slate-800">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
                          <Cpu className="w-3.5 h-3.5 text-blue-400" />
                          Temporal CNN
                        </span>
                        <span
                          className={`text-[11px] font-mono font-bold ${
                            activeCase.cnn_prediction === 1 ? 'text-rose-400' : 'text-emerald-400'
                          }`}
                        >
                          {activeCase.cnn_prediction === 1 ? 'ANOMALY (1)' : 'NORMAL (0)'}
                        </span>
                      </div>
                      <div className="mt-2 text-xs font-mono flex justify-between text-slate-400">
                        <span>Anomaly Probability:</span>
                        <span className="text-white font-semibold">
                          {activeCase.cnn_anomaly_probability !== undefined
                            ? `${(activeCase.cnn_anomaly_probability * 100).toFixed(1)}%`
                            : activeCase.cnn_probability !== undefined
                            ? `${(activeCase.cnn_probability * 100).toFixed(1)}%`
                            : '--'}
                        </span>
                      </div>
                    </div>

                    {/* IF Evidence */}
                    <div className="p-3.5 rounded-lg bg-slate-950 border border-slate-800">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
                          <Layers className="w-3.5 h-3.5 text-purple-400" />
                          Isolation Forest
                        </span>
                        <span
                          className={`text-[11px] font-mono font-bold ${
                            activeCase.if_prediction === 1 ? 'text-rose-400' : 'text-emerald-400'
                          }`}
                        >
                          {activeCase.if_prediction === 1 ? 'ANOMALY (1)' : 'NORMAL (0)'}
                        </span>
                      </div>
                      <div className="mt-2 text-xs font-mono flex justify-between text-slate-400">
                        <span>Decision Score:</span>
                        <span className="text-white font-semibold">
                          {typeof activeCase.if_decision_score === 'number'
                            ? activeCase.if_decision_score.toFixed(4)
                            : typeof activeCase.if_score === 'number'
                            ? activeCase.if_score.toFixed(4)
                            : '--'}
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* 2. Sensor Snapshot (if available) */}
                {(activeCase.sensors || activeCase.sensor_snapshot) && (
                  <div className="mt-5">
                    <h4 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
                      2. Sensor Telemetry Snapshot at Disagreement
                    </h4>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      {SENSOR_LIST.map((sensorId) => {
                        const meta = SENSOR_METADATA[sensorId];
                        const snapshot = activeCase.sensors || activeCase.sensor_snapshot || {};
                        const val = snapshot[sensorId];
                        const hasVal = typeof val === 'number';
                        const isOutside = hasVal && (val < meta.normalMin || val > meta.normalMax);

                        return (
                          <div
                            key={sensorId}
                            className={`p-2.5 rounded-lg border ${
                              isOutside
                                ? 'bg-amber-950/20 border-amber-500/30'
                                : 'bg-slate-950 border-slate-800/80'
                            }`}
                          >
                            <div className="text-[10px] text-slate-400 truncate" title={meta.label}>
                              {meta.label}
                            </div>
                            <div className="mt-1 flex items-baseline justify-between font-mono">
                              <span
                                className={`text-sm font-bold tabular-nums ${
                                  hasVal
                                    ? isOutside
                                      ? 'text-amber-300'
                                      : 'text-slate-100'
                                    : 'text-slate-500'
                                }`}
                              >
                                {hasVal ? val.toFixed(meta.precision) : '--'}
                              </span>
                              <span className="text-[10px] text-slate-400">{meta.unit}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* 3. Tiebreaker Recommendation & Fault Memory */}
                {activeCase.tiebreaker ? (
                  <div className="mt-5 p-4 rounded-xl bg-blue-950/20 border border-blue-500/30">
                    <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-3 border-b border-blue-500/20 gap-2">
                      <div className="flex items-center gap-2">
                        <ShieldAlert className="w-4 h-4 text-blue-400" />
                        <span className="text-xs font-bold text-white uppercase tracking-wider">
                          3. Groq Tiebreaker Recommendation
                        </span>
                      </div>
                      <div className="flex items-center gap-2 text-xs font-mono">
                        {activeCase.tiebreaker.confidence !== undefined && (
                          <>
                            <span className="text-slate-400">Confidence:</span>
                            <span className="text-blue-300 font-bold">
                              {(activeCase.tiebreaker.confidence * 100).toFixed(0)}%
                            </span>
                            <span className="text-slate-400">·</span>
                          </>
                        )}
                        <span className="text-slate-400">Provider:</span>
                        <span className="text-slate-200">
                          {activeCase.tiebreaker.provider || 'Groq'}
                        </span>
                      </div>
                    </div>

                    <div className="mt-3">
                      <div className="flex items-center gap-2 mb-1.5">
                        <span className="text-xs text-slate-400">Recommendation:</span>
                        <span
                          className={`text-xs font-bold font-mono px-2 py-0.5 rounded border ${
                            activeCase.tiebreaker.recommendation === 'ANOMALY'
                              ? 'bg-rose-500/20 text-rose-300 border-rose-500/40'
                              : 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                          }`}
                        >
                          {activeCase.tiebreaker.recommendation}
                        </span>
                      </div>
                      <p className="text-xs text-slate-200 leading-relaxed mt-2 bg-slate-950/70 p-3 rounded-lg border border-slate-800">
                        {activeCase.tiebreaker.rationale}
                      </p>
                    </div>

                    {/* Historical Fault Cases */}
                    {activeCase.tiebreaker.historical_cases &&
                      activeCase.tiebreaker.historical_cases.length > 0 && (
                        <div className="mt-3 pt-3 border-t border-blue-500/20">
                          <div className="text-[11px] font-semibold text-slate-300 mb-2 flex items-center gap-1.5">
                            <Database className="w-3.5 h-3.5 text-purple-400" />
                            <span>ChromaDB Fault Memory Retrieved Cases</span>
                          </div>

                          <div className="space-y-1.5">
                            {activeCase.tiebreaker.historical_cases.map((hist, idx) => {
                              const diagnosis =
                                hist.metadata?.resolved_diagnosis ||
                                hist.metadata?.ai_recommendation ||
                                "UNKNOWN";

                              const similarity =
                                typeof hist.distance === "number"
                                  ? Math.max(0, 1 - hist.distance / 2) * 100
                                  : null;

                              return (
                                <div
                                  key={hist.case_id || idx}
                                  className="p-2 rounded bg-slate-950/60 border border-slate-800 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-1"
                                >
                                  <div className="flex flex-col gap-1">
                                    <span className="font-mono text-blue-400 font-semibold">
                                      {hist.case_id || "Unknown case"}
                                    </span>

                                    <span className="text-slate-400">
                                      {hist.evidence_quality || "Historical record"}
                                    </span>
                                  </div>

                                  <div className="flex items-center gap-2 font-mono text-[11px]">
                                    {similarity !== null && (
                                      <>
                                        <span className="text-slate-400">Similarity:</span>
                                        <span className="text-purple-300 font-bold">
                                          {similarity.toFixed(2)}%
                                        </span>
                                      </>
                                    )}

                                    <span
                                      className={`px-1.5 py-0.5 rounded ${
                                        diagnosis === "ANOMALY"
                                          ? "bg-rose-500/20 text-rose-400"
                                          : diagnosis === "NORMAL"
                                          ? "bg-emerald-500/20 text-emerald-400"
                                          : "bg-slate-500/20 text-slate-400"
                                      }`}
                                    >
                                      {diagnosis}
                                    </span>
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}
                  </div>
                ) : (
                  <div className="mt-4 p-3 rounded-lg bg-slate-950 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="text-xs text-slate-400 flex items-center gap-2">
                      <Info className="w-4 h-4 text-slate-400" />
                      <span>
                        {activeCase.tiebreaker_error || 'No Tiebreaker analysis requested for this disagreement.'}
                      </span>
                    </div>
                    <button
                      onClick={handleAskTiebreaker}
                      disabled={isAskingTiebreaker || !isBackendConnected}
                      className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold disabled:opacity-50 whitespace-nowrap"
                    >
                      <ShieldAlert className="w-3.5 h-3.5" />
                      {isAskingTiebreaker ? 'Analyzing disagreement...' : 'Ask Tiebreaker'}
                    </button>
                  </div>
                )}

                {/* 4. Operator HITL Decision Action */}
                <div className="mt-6 pt-5 border-t border-slate-800">
                  <h4 className="text-xs font-semibold text-white uppercase tracking-wider mb-3">
                    4. Operator HITL Decision Action
                  </h4>

                  { !['PENDING', 'AWAITING_REVIEW'].includes(String(activeCase.status ?? '').toUpperCase()) ? (
                    <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
                      <div>
                        <div className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                          <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                          <span>
                            Resolved via <strong className="font-mono text-blue-400">{activeCase.resolved_action}</strong>
                          </span>
                        </div>
                        <div className="text-xs text-slate-400 mt-1">
                          Final Diagnosis: <strong className="text-white font-mono">{activeCase.resolved_diagnosis || activeCase.status}</strong>
                          {activeCase.resolution && ` — "${activeCase.resolution}"`}
                        </div>
                        {activeCase.requires_follow_up && (
                          <div className="text-[11px] text-amber-400 font-medium mt-1">
                            Requires follow-up by plant maintenance crew.
                          </div>
                        )}
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-4">
                      {/* 3 Main Action Buttons */}
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                        {/* Approve Button */}
                        <button
                          onClick={() => handleAction('APPROVE')}
                          disabled={isSubmitting || !isBackendConnected}
                          className="flex flex-col items-center justify-center p-3.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-semibold transition-all shadow-md shadow-emerald-600/20 disabled:opacity-50 text-center"
                        >
                          <CheckCircle2 className="w-5 h-5 mb-1" />
                          <span className="text-xs">Approve Recommendation</span>
                          <span className="text-[10px] text-emerald-100/80 font-normal mt-0.5">
                            Accept {activeCase.tiebreaker?.recommendation || 'Recommendation'}
                          </span>
                        </button>

                        {/* Override Button */}
                        <button
                          onClick={() => setIsOverrideOpen(!isOverrideOpen)}
                          disabled={isSubmitting || !isBackendConnected}
                          className={`flex flex-col items-center justify-center p-3.5 rounded-xl border text-center transition-all ${
                            isOverrideOpen
                              ? 'bg-blue-600 text-white border-blue-500 shadow-md shadow-blue-600/20'
                              : 'bg-slate-800 hover:bg-slate-700 text-slate-200 border-slate-700'
                          } disabled:opacity-50`}
                        >
                          <UserCheck className="w-5 h-5 mb-1 text-blue-400" />
                          <span className="text-xs font-semibold">Override Decision</span>
                          <span className="text-[10px] text-slate-400 font-normal mt-0.5">
                            Set custom diagnosis &amp; rationale
                          </span>
                        </button>

                        {/* Escalate Button */}
                        <button
                          onClick={() => handleAction('ESCALATE')}
                          disabled={isSubmitting || !isBackendConnected}
                          className="flex flex-col items-center justify-center p-3.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 hover:text-white transition-all text-center disabled:opacity-50"
                        >
                          <AlertTriangle className="w-5 h-5 mb-1 text-amber-400" />
                          <span className="text-xs font-semibold">Escalate Case</span>
                          <span className="text-[10px] text-slate-400 font-normal mt-0.5">
                            Request field inspection
                          </span>
                        </button>
                      </div>

                      {/* Override Form Panel */}
                      {isOverrideOpen && (
                        <div className="p-4 rounded-xl bg-slate-950 border border-blue-500/40 animate-in fade-in duration-150 space-y-3">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-semibold text-white">
                              Override Parameters:
                            </span>
                            <span className="text-[10px] text-slate-400 font-medium">
                              Required: Diagnosis &amp; Non-empty Rationale
                            </span>
                          </div>

                          <div className="flex items-center gap-3">
                            <label className="text-xs text-slate-300">Target Diagnosis:</label>
                            <div className="flex items-center gap-2">
                              {(['NORMAL', 'ANOMALY', 'UNCERTAIN'] as HITLDiagnosis[]).map((diag) => (
                                <button
                                  key={diag}
                                  type="button"
                                  onClick={() => setOverrideDiagnosis(diag)}
                                  className={`px-3 py-1 rounded text-xs font-mono font-semibold transition-colors ${
                                    overrideDiagnosis === diag
                                      ? 'bg-blue-600 text-white'
                                      : 'bg-slate-800 text-slate-400 hover:text-white'
                                  }`}
                                >
                                  {diag}
                                </button>
                              ))}
                            </div>
                          </div>

                          <div>
                            <label className="text-xs text-slate-300 block mb-1">
                              Resolution Rationale (Required):
                            </label>
                            <textarea
                              value={resolutionText}
                              onChange={(e) => setResolutionText(e.target.value)}
                              placeholder="e.g. Transient pressure drop aligns with scheduled solenoid cycle venting; vibration spectra remain within baseline."
                              rows={2}
                              className="w-full bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-white placeholder-slate-500 focus:outline-hidden focus:border-blue-500"
                            />
                          </div>

                          <div className="flex justify-end gap-2 pt-1">
                            <button
                              type="button"
                              onClick={() => setIsOverrideOpen(false)}
                              className="px-3 py-1.5 text-xs text-slate-400 hover:text-white"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              onClick={() => handleAction('OVERRIDE')}
                              disabled={!resolutionText.trim() || isSubmitting}
                              className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold disabled:opacity-50"
                            >
                              <Send className="w-3.5 h-3.5" />
                              <span>{isSubmitting ? 'Submitting...' : 'Submit Override to Backend'}</span>
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};