/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  Layers,
  Cpu,
  ArrowRight,
  ShieldCheck,
  ShieldAlert,
  Info,
  Clock,
  Sparkles,
} from 'lucide-react';
import { WindowInference } from '../types/sentinel';

interface InferenceStatusPanelProps {
  inference: WindowInference | null;
  onNavigateToReview: () => void;
  cnnThreshold: number;
  ifThreshold: number;
}

export const InferenceStatusPanel: React.FC<InferenceStatusPanelProps> = ({
  inference,
  onNavigateToReview,
  cnnThreshold,
  ifThreshold,
}) => {
  if (!inference) {
    return (
      <div className="w-full bg-slate-900/90 border border-slate-800 rounded-xl p-6 text-center shadow-lg">
        <div className="flex flex-col items-center justify-center py-6 text-slate-400">
          <Layers className="w-8 h-8 text-slate-500 mb-2 animate-pulse" />
          <h3 className="text-sm font-semibold text-slate-300">
            Awaiting Synchronized Inference Telemetry
          </h3>
          <p className="text-xs text-slate-400 mt-1 max-w-md">
            Start a stream replay above to receive sliding window inferences from the Temporal CNN and Isolation Forest backend models.
          </p>
        </div>
      </div>
    );
  }

  const { cnn, isolationForest, agreement, tiebreaker } = inference;

  const isAgree = agreement.status === 'AGREE';
  const cnnIsAnomaly = cnn.prediction === 1;
  const ifIsAnomaly = isolationForest.prediction === 1;

  // Use authoritative threshold from backend (fallback to inference prop or status prop)
  const activeCNNThreshold = cnn.threshold ?? cnnThreshold ?? 0.205;
  const activeIFThreshold = isolationForest.threshold ?? ifThreshold ?? 0.0;

  // Probabilities: backend provides anomaly_probability & normal_probability
  const anomalyProb = cnn.anomaly_probability ?? (cnnIsAnomaly ? cnn.probability : 1 - cnn.probability);
  const normalProb = cnn.normal_probability ?? (1 - anomalyProb);

  const anomalyPct = (anomalyProb * 100).toFixed(1);
  const normalPct = (normalProb * 100).toFixed(1);

  // IF Decision Score is NOT a percentage. Format as float.
  const ifScore = isolationForest.decision_score;
  const ifScoreFormatted = typeof ifScore === 'number' ? ifScore.toPrecision(8) : '--';

  return (
    <div className="w-full bg-slate-900/90 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-3 border-b border-slate-800 gap-2">
        <div>
          <h3 className="text-sm font-bold text-white tracking-wide uppercase flex items-center gap-2">
            <Layers className="w-4 h-4 text-blue-400" />
            Synchronized Model Inference &amp; Decision Pipeline
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Phase 1 dual-detector evaluation and Phase 2 consensus arbitration for Window #{inference.windowIndex}
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs font-mono text-slate-400">
          <span className="flex items-center gap-1">
            <Clock className="w-3.5 h-3.5 text-slate-500" />
            <span className="text-slate-200 font-semibold">{inference.timestamp || '--'}</span>
          </span>
          {inference.groundTruth !== undefined && inference.groundTruth !== null && (
            <span
              className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                inference.groundTruth === 1
                  ? 'bg-rose-500/10 text-rose-300 border-rose-500/30'
                  : 'bg-slate-800 text-slate-300 border-slate-700'
              }`}
              title="SKAB recorded ground truth label for offline validation comparison"
            >
              Benchmark Truth: {inference.groundTruth === 1 ? 'ANOMALY (1)' : 'NORMAL (0)'}
            </span>
          )}
        </div>
      </div>

      {/* 4 Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Card 1: Temporal CNN */}
        <div className="p-4 rounded-xl bg-slate-950 border border-slate-800/80 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="font-semibold text-slate-300 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-blue-400" />
                Temporal CNN
              </span>
              <span
                className={`font-mono text-[10px] font-semibold px-2 py-0.5 rounded border ${
                  cnnIsAnomaly
                    ? 'bg-rose-500/10 text-rose-400 border-rose-500/20'
                    : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20'
                }`}
              >
                {cnn.prediction_label || (cnnIsAnomaly ? 'ANOMALY (1)' : 'NORMAL (0)')}
              </span>
            </div>

            <div className="mt-2 space-y-1.5">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-slate-400">Anomaly Prob:</span>
                <span className={`font-bold tabular-nums ${cnnIsAnomaly ? 'text-rose-400' : 'text-slate-200'}`}>
                  {anomalyPct}%
                </span>
              </div>

              {/* Anomaly Probability progress bar with backend threshold marker */}
              <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden relative">
                <div
                  className={`h-full transition-all duration-300 ${
                    cnnIsAnomaly ? 'bg-rose-500' : 'bg-blue-500'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(1, Number(anomalyPct)))}%` }}
                />
                {/* CNN Decision Threshold Line */}
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-amber-400 z-10"
                  style={{ left: `${(activeCNNThreshold * 100).toFixed(1)}%` }}
                  title={`Decision Threshold: ${(activeCNNThreshold * 100).toFixed(1)}%`}
                />
              </div>

              <div className="flex justify-between text-[10px] font-mono text-slate-400 pt-0.5">
                <span>Normal Prob: {normalPct}%</span>
                {cnn.raw_score !== undefined && (
                  <span>Raw Logit: {cnn.raw_score.toFixed(3)}</span>
                )}
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/60 flex items-center justify-between text-[11px] text-slate-400 font-mono">
            <span>Threshold: {activeCNNThreshold.toFixed(3)}</span>
            <span className={cnnIsAnomaly ? 'text-rose-400 font-medium' : 'text-emerald-400 font-medium'}>
              {cnnIsAnomaly ? 'Above Threshold' : 'Below Threshold'}
            </span>
          </div>
        </div>

        {/* Card 2: Isolation Forest */}
        <div className="p-4 rounded-xl bg-slate-950 border border-slate-800/80 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="font-semibold text-slate-300 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-purple-400" />
                Isolation Forest
              </span>
              <span
                className={`font-mono text-[10px] font-semibold px-2 py-0.5 rounded border ${
                  ifIsAnomaly
                    ? 'bg-rose-500/10 text-rose-400 border-rose-500/20'
                    : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20'
                }`}
              >
                {isolationForest.prediction_label || (ifIsAnomaly ? 'ANOMALY (1)' : 'NORMAL (0)')}
              </span>
            </div>

            <div className="mt-2 space-y-1">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-slate-400">Decision Score:</span>
                <span className={`font-bold tabular-nums ${ifIsAnomaly ? 'text-rose-400' : 'text-slate-200'}`}>
                  {ifScoreFormatted}
                </span>
              </div>

              <div className="text-[10px] text-slate-400 mt-1 leading-normal">
                {isolationForest.interpretation ||
                  (ifIsAnomaly
                    ? 'Score < 0.0: Sample lies in lower-depth partition (anomaly outlier).'
                    : 'Score >= 0.0: Sample lies in standard tree depth (inlier envelope).')}
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/60 flex items-center justify-between text-[11px] text-slate-400 font-mono">
            <span>Threshold: {activeIFThreshold.toFixed(1)}</span>
            <span className={ifIsAnomaly ? 'text-rose-400 font-medium' : 'text-emerald-400 font-medium'}>
              {ifIsAnomaly ? 'Anomaly (< 0.0)' : 'Inlier (>= 0.0)'}
            </span>
          </div>
        </div>

        {/* Card 3: Agreement Engine */}
        <div
          className={`p-4 rounded-xl border flex flex-col justify-between transition-colors ${
            isAgree
              ? 'bg-emerald-950/20 border-emerald-500/30'
              : 'bg-amber-950/25 border-amber-500/40'
          }`}
        >
          <div>
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="font-semibold text-slate-300">Agreement Engine</span>
              <div className="flex items-center gap-1.5">
                {isAgree ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                ) : (
                  <AlertTriangle className="w-4 h-4 text-amber-400" />
                )}
                <span
                  className={`font-mono text-xs font-bold tracking-wider ${
                    isAgree ? 'text-emerald-400' : 'text-amber-400'
                  }`}
                >
                  {agreement.status}
                </span>
              </div>
            </div>

            <p className="text-xs text-slate-300 mt-2 leading-relaxed">
              {agreement.reason ||
                (isAgree
                  ? `Consensus reached: Both models predict ${cnnIsAnomaly ? 'ANOMALY' : 'NORMAL'}.`
                  : `Disagreement detected: CNN=${cnn.prediction} vs IF=${isolationForest.prediction}. Triggering Phase 3 arbitration.`)}
            </p>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/60 flex items-center justify-between text-[11px] text-slate-400 font-mono">
            <span>Phase 2 Status:</span>
            <span className={isAgree ? 'text-emerald-400 font-medium' : 'text-amber-400 font-medium'}>
              {isAgree ? 'Consensus Reached' : 'Disagreement Flagged'}
            </span>
          </div>
        </div>

        {/* Card 4: Final Decision / Review Status */}
        <div className="p-4 rounded-xl bg-slate-950 border border-slate-800/80 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="font-semibold text-slate-300">SENTINEL Action</span>
              {isAgree ? (
                <ShieldCheck className="w-4 h-4 text-blue-400" />
              ) : (
                <ShieldAlert className="w-4 h-4 text-amber-400" />
              )}
            </div>

            <div className="mt-2">
              <div className="text-xs font-bold font-mono text-white">
                {isAgree ? (
                  cnnIsAnomaly ? (
                    <span className="text-rose-400">AUTOMATIC ANOMALY (Consensus)</span>
                  ) : (
                    <span className="text-emerald-400">AUTOMATIC NORMAL (Consensus)</span>
                  )
                ) : (
                  <span className="text-amber-400">PENDING HUMAN REVIEW</span>
                )}
              </div>
              {!isAgree && inference.caseId && (
                <div className="mt-1 text-[10px] font-mono text-amber-300/80">
                  Case: {inference.caseId}
                </div>
              )}

              {/* Show tiebreaker info if available */}
              {tiebreaker ? (
                <div className="mt-2 p-2 rounded bg-slate-900 border border-slate-800 text-[11px] text-slate-300">
                  <div className="flex items-center gap-1 text-blue-400 font-semibold mb-0.5">
                    <Sparkles className="w-3 h-3" />
                    <span>Groq Recommendation: {tiebreaker.recommendation}</span>
                  </div>
                  <p className="line-clamp-2 text-slate-400 text-[10px]">
                    {tiebreaker.rationale}
                  </p>
                </div>
              ) : (
                <p className="text-xs text-slate-400 mt-1">
                  {isAgree
                    ? 'Both detectors aligned. Plant policy executed automatically.'
                    : 'Tiebreaker and Fault Memory engaged on disagreement.'}
                </p>
              )}
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/60">
            {!isAgree ? (
              <button
                onClick={onNavigateToReview}
                className="w-full flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 text-amber-300 border border-amber-500/30 text-xs font-semibold transition-colors"
              >
                <span>Open in Review Panel</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : (
              <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
                <span>Routing:</span>
                <span className="text-slate-300">Auto-resolved</span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Benchmark Replay Disclaimer */}
      <div className="text-[11px] text-slate-400 flex items-center gap-1.5 pt-1 border-t border-slate-800/50">
        <Info className="w-3.5 h-3.5 text-slate-400 shrink-0" />
        <span>
          Replay Mode: Telemetry and inference windows stream recorded SKAB benchmark experiments. This dashboard evaluates model decisions and does not directly monitor live physical equipment.
        </span>
      </div>
    </div>
  );
};
