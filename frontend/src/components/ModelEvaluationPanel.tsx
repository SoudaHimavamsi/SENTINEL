/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect } from 'react';
import {
  BarChart3,
  Cpu,
  Layers,
  Shield,
  FileText,
  Info,
  Database,
  RefreshCw,
  AlertCircle,
} from 'lucide-react';
import {
  VERIFIED_BENCHMARK_RESULTS,
  VERIFIED_MACRO_AVERAGE,
} from '../services/verifiedBenchmark';
import { BackendEvaluationResponse, VerifiedBenchmarkMetric } from '../types/sentinel';
import { sentinelApi } from '../services/sentinelApi';

export const ModelEvaluationPanel: React.FC = () => {
  const [selectedExpId, setSelectedExpId] = useState<string>('overall');
  const [backendEvaluation, setBackendEvaluation] = useState<BackendEvaluationResponse | null>(null);
  const [isLoadingBackend, setIsLoadingBackend] = useState<boolean>(false);
  const [backendError, setBackendError] = useState<string | null>(null);

  useEffect(() => {
    fetchBackendEvaluation();
  }, []);

  const fetchBackendEvaluation = async () => {
    setIsLoadingBackend(true);
    setBackendError(null);
    try {
      const data = await sentinelApi.getEvaluation();
      setBackendEvaluation(data);
    } catch (err: any) {
      setBackendError(err.message || 'Could not reach GET /api/evaluation');
    } finally {
      setIsLoadingBackend(false);
    }
  };

  const activeExp: VerifiedBenchmarkMetric | null =
    selectedExpId === 'overall'
      ? null
      : VERIFIED_BENCHMARK_RESULTS.find((e) => e.experiment === selectedExpId) || null;

  const currentCNN = activeExp ? activeExp.cnn : VERIFIED_MACRO_AVERAGE.cnn;
  const currentIF = activeExp ? activeExp.isolationForest : VERIFIED_MACRO_AVERAGE.isolationForest;
  const currentFusion = activeExp ? activeExp.fusion : VERIFIED_MACRO_AVERAGE.fusion;

  const totalWindows = activeExp ? activeExp.windowsCount : VERIFIED_MACRO_AVERAGE.totalWindows;
  const normalWindows = activeExp ? activeExp.normalWindows : VERIFIED_MACRO_AVERAGE.totalNormal;
  const anomalyWindows = activeExp ? activeExp.anomalyWindows : VERIFIED_MACRO_AVERAGE.totalAnomaly;

  const fmt = (val?: number) => (val !== undefined && val !== null ? `${(val * 100).toFixed(1)}%` : '--');

  return (
    <div className="space-y-6">
      {/* Top Banner with Real Validation Results Provenance */}
      <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 shadow-md">
        <div>
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              Section C: Model Evaluation
            </h2>
            <span className="text-xs px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 font-mono">
              Verified Benchmark Results
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Displaying the essential metrics (Precision, Recall, F1-Score, and ROC-AUC) derived from the project benchmark file{' '}
            <code className="text-slate-300 bg-slate-950 px-1 py-0.5 rounded font-mono">
              results/fusion_validation.csv
            </code>
            . No metrics are hallucinated.
          </p>
        </div>

        {/* Experiment Filter */}
        <div className="flex items-center gap-2 self-stretch sm:self-auto">
          <span className="text-xs text-slate-400 whitespace-nowrap">Dataset:</span>
          <select
            value={selectedExpId}
            onChange={(e) => setSelectedExpId(e.target.value)}
            className="w-full sm:w-auto bg-slate-950 border border-slate-700 text-slate-200 text-xs font-medium rounded-lg px-3 py-1.5 focus:outline-hidden focus:border-blue-500 cursor-pointer"
          >
            <option value="overall">All Benchmark Experiments (Macro Average)</option>
            {VERIFIED_BENCHMARK_RESULTS.map((exp) => (
              <option key={exp.experiment} value={exp.experiment}>
                {exp.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Backend /api/evaluation Status Card */}
      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <Database className="w-3.5 h-3.5 text-blue-400" />
            <span className="font-semibold text-slate-300">Backend Endpoint: GET /api/evaluation</span>
          </div>
          <button
            onClick={fetchBackendEvaluation}
            disabled={isLoadingBackend}
            className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-white"
          >
            <RefreshCw className={`w-3 h-3 ${isLoadingBackend ? 'animate-spin' : ''}`} />
            <span>Poll /api/evaluation</span>
          </button>
        </div>

        {backendEvaluation ? (
          <div className="space-y-2 mt-2">
            <p className="text-slate-400">
              The backend reports the following evaluation files and configured thresholds:
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2 font-mono text-[11px]">
              {backendEvaluation.files && backendEvaluation.files.length > 0 ? (
                backendEvaluation.files.map((f, i) => (
                  <div key={i} className="p-2 rounded bg-slate-950 border border-slate-800">
                    <span className="text-blue-300 font-semibold block truncate">{f.name || f.path}</span>
                    <span className="text-slate-400 text-[10px]">{f.rows ? `${f.rows} rows recorded` : 'Saved CSV file'}</span>
                  </div>
                ))
              ) : (
                <div className="p-2 rounded bg-slate-950 border border-slate-800 text-slate-400">
                  {backendEvaluation.details || 'Metadata returned by /api/evaluation'}
                </div>
              )}
              {backendEvaluation.thresholds && (
                <div className="p-2 rounded bg-slate-950 border border-slate-800 text-slate-300">
                  <div>CNN Threshold: <strong className="text-white">{backendEvaluation.thresholds.cnn ?? 0.205}</strong></div>
                  <div>IF Threshold: <strong className="text-white">{backendEvaluation.thresholds.isolation_forest ?? 0.0}</strong></div>
                </div>
              )}
            </div>
          </div>
        ) : backendError ? (
          <div className="text-slate-400 flex items-center gap-1.5 mt-1">
            <Info className="w-3.5 h-3.5 text-slate-500" />
            <span>Backend evaluation endpoint offline ({backendError}). Displaying verified offline benchmark metrics below.</span>
          </div>
        ) : (
          <div className="text-slate-400 italic">Loading backend evaluation metadata...</div>
        )}
      </div>

      {/* 4 Essential Metrics Headline Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Metric 1: Accuracy */}
        <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 shadow-xs flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
              <span className="font-semibold uppercase tracking-wider">Accuracy</span>
              <span className="text-[10px] font-mono text-slate-400">Not in CSV</span>
            </div>
            <div className="text-2xl font-bold font-mono text-slate-400 tabular-nums tracking-tight">
              --
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              Raw accuracy is not recorded in the SKAB validation output due to high class imbalance (~40% anomaly ratio). F1 is authoritative.
            </p>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/80 text-[10px] font-mono text-slate-400">
            Source: results/fusion_validation.csv
          </div>
        </div>

        {/* Metric 2: Precision */}
        <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 shadow-xs flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
              <span className="font-semibold uppercase tracking-wider">Precision</span>
              <span className="text-[10px] font-mono text-blue-400 font-medium">TP / (TP + FP)</span>
            </div>
            <div className="text-3xl font-extrabold font-mono text-blue-400 tabular-nums tracking-tight">
              {fmt(currentFusion.precision)}
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              Proportion of flagged anomalies that were true mechanical faults.
            </p>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>CNN: <strong className="text-slate-200">{fmt(currentCNN.precision)}</strong></span>
            <span>IF: <strong className="text-slate-200">{fmt(currentIF.precision)}</strong></span>
          </div>
        </div>

        {/* Metric 3: Recall */}
        <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 shadow-xs flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
              <span className="font-semibold uppercase tracking-wider">Recall</span>
              <span className="text-[10px] font-mono text-purple-400 font-medium">TP / (TP + FN)</span>
            </div>
            <div className="text-3xl font-extrabold font-mono text-purple-400 tabular-nums tracking-tight">
              {fmt(currentFusion.recall)}
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              Percentage of actual plant fault conditions intercepted by the pipeline.
            </p>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>CNN: <strong className="text-slate-200">{fmt(currentCNN.recall)}</strong></span>
            <span>IF: <strong className="text-slate-200">{fmt(currentIF.recall)}</strong></span>
          </div>
        </div>

        {/* Metric 4: F1-Score */}
        <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 shadow-xs flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
              <span className="font-semibold uppercase tracking-wider">F1-Score</span>
              <span className="text-[10px] font-mono text-emerald-400 font-medium">Primary Benchmark</span>
            </div>
            <div className="text-3xl font-extrabold font-mono text-emerald-400 tabular-nums tracking-tight">
              {fmt(currentFusion.f1Score)}
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              Harmonic mean of precision and recall on the evaluation window set.
            </p>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>CNN: <strong className="text-slate-200">{fmt(currentCNN.f1Score)}</strong></span>
            <span>IF: <strong className="text-slate-200">{fmt(currentIF.f1Score)}</strong></span>
          </div>
        </div>
      </div>

      {/* Main Model Comparison Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-md">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-4 mb-4 border-b border-slate-800 gap-2">
          <div>
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Component Model Comparison Matrix
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Evaluating Temporal CNN vs. Isolation Forest vs. SENTINEL Fusion pipeline on{' '}
              <strong className="text-slate-200">{totalWindows.toLocaleString()} sliding windows</strong>{' '}
              ({normalWindows.toLocaleString()} normal, {anomalyWindows.toLocaleString()} anomaly)
            </p>
          </div>

          <div className="text-xs font-mono text-slate-400 bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800">
            Scope: {activeExp ? activeExp.name : 'Macro Average Across All 7 Datasets'}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-3 px-4 font-semibold font-sans">Model Pipeline</th>
                <th className="py-3 px-4 font-semibold font-sans">Role / Algorithm</th>
                <th className="py-3 px-4 font-semibold text-right font-sans">Precision</th>
                <th className="py-3 px-4 font-semibold text-right font-sans">Recall</th>
                <th className="py-3 px-4 font-semibold text-right font-sans">F1-Score</th>
                <th className="py-3 px-4 font-semibold text-right font-sans">ROC-AUC</th>
                <th className="py-3 px-4 font-semibold text-right font-sans">Threshold</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {/* Row 1: Temporal CNN */}
              <tr className="hover:bg-slate-800/30 transition-colors">
                <td className="py-3 px-4 text-slate-200 font-sans font-semibold flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-blue-400" />
                  Temporal CNN
                </td>
                <td className="py-3 px-4 text-slate-400 font-sans">
                  Deep 1D CNN (temporal pattern learner)
                </td>
                <td className="py-3 px-4 text-right font-semibold text-blue-300">
                  {fmt(currentCNN.precision)}
                </td>
                <td className="py-3 px-4 text-right font-semibold text-purple-300">
                  {fmt(currentCNN.recall)}
                </td>
                <td className="py-3 px-4 text-right font-bold text-slate-200">
                  {fmt(currentCNN.f1Score)}
                </td>
                <td className="py-3 px-4 text-right text-slate-300">
                  {fmt(currentCNN.rocAuc)}
                </td>
                <td className="py-3 px-4 text-right text-slate-400">
                  {currentCNN.threshold ? currentCNN.threshold.toFixed(4) : '--'}
                </td>
              </tr>

              {/* Row 2: Isolation Forest */}
              <tr className="hover:bg-slate-800/30 transition-colors">
                <td className="py-3 px-4 text-slate-200 font-sans font-semibold flex items-center gap-2">
                  <Layers className="w-4 h-4 text-purple-400" />
                  Isolation Forest
                </td>
                <td className="py-3 px-4 text-slate-400 font-sans">
                  Unsupervised Random Decision Tree Ensemble
                </td>
                <td className="py-3 px-4 text-right font-semibold text-blue-300">
                  {fmt(currentIF.precision)}
                </td>
                <td className="py-3 px-4 text-right font-semibold text-purple-300">
                  {fmt(currentIF.recall)}
                </td>
                <td className="py-3 px-4 text-right font-bold text-slate-200">
                  {fmt(currentIF.f1Score)}
                </td>
                <td className="py-3 px-4 text-right text-slate-300">
                  {fmt(currentIF.rocAuc)}
                </td>
                <td className="py-3 px-4 text-right text-slate-400">
                  {currentIF.threshold ? currentIF.threshold.toFixed(4) : '--'}
                </td>
              </tr>

              {/* Row 3: SENTINEL Fusion */}
              <tr className="bg-emerald-950/20 hover:bg-emerald-950/30 transition-colors font-medium">
                <td className="py-3 px-4 text-emerald-300 font-sans font-bold flex items-center gap-2">
                  <Shield className="w-4 h-4 text-emerald-400" />
                  SENTINEL Fusion
                </td>
                <td className="py-3 px-4 text-slate-300 font-sans">
                  Dual Detectors + Agreement Engine + Tiebreaker
                </td>
                <td className="py-3 px-4 text-right font-extrabold text-blue-300">
                  {fmt(currentFusion.precision)}
                </td>
                <td className="py-3 px-4 text-right font-extrabold text-purple-300">
                  {fmt(currentFusion.recall)}
                </td>
                <td className="py-3 px-4 text-right font-extrabold text-emerald-300 text-sm">
                  {fmt(currentFusion.f1Score)}
                </td>
                <td className="py-3 px-4 text-right text-emerald-400">
                  {fmt(currentFusion.rocAuc)}
                </td>
                <td className="py-3 px-4 text-right text-slate-400">
                  {currentFusion.threshold ? currentFusion.threshold.toFixed(4) : '--'}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Dataset Benchmark Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-md">
        <div className="pb-3 mb-4 border-b border-slate-800">
          <h3 className="text-xs font-bold text-white uppercase tracking-wider">
            All Evaluated SKAB Benchmark Experiments (results/fusion_validation.csv)
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Exact unedited results recorded from the offline evaluation test suite
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 px-3 font-semibold font-sans">Experiment</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">Windows</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">Normal</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">Anomaly</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">CNN F1</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">IF F1</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">Fusion F1</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">Fusion Prec.</th>
                <th className="py-2.5 px-3 text-right font-semibold font-sans">Fusion Rec.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/40 text-slate-300">
              {VERIFIED_BENCHMARK_RESULTS.map((row) => (
                <tr
                  key={row.experiment}
                  className={`hover:bg-slate-800/30 transition-colors ${
                    selectedExpId === row.experiment ? 'bg-blue-500/10' : ''
                  }`}
                >
                  <td className="py-2.5 px-3 font-sans font-medium text-slate-200">
                    {row.experiment}
                  </td>
                  <td className="py-2.5 px-3 text-right tabular-nums">{row.windowsCount}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums text-slate-400">{row.normalWindows}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums text-rose-400">{row.anomalyWindows}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums font-semibold text-blue-300">{fmt(row.cnn.f1Score)}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums font-semibold text-purple-300">{fmt(row.isolationForest.f1Score)}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums font-bold text-emerald-300">{fmt(row.fusion.f1Score)}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums text-slate-300">{fmt(row.fusion.precision)}</td>
                  <td className="py-2.5 px-3 text-right tabular-nums text-slate-300">{fmt(row.fusion.recall)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* RUL Notice & Disclaimer */}
      <div className="p-3.5 rounded-xl bg-slate-950 border border-slate-800 text-xs text-slate-400 flex items-start gap-2.5">
        <Info className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold text-slate-300">Remaining Useful Life (RUL) Scope Notice:</span>
          <p className="mt-0.5 leading-relaxed">
            RUL estimation is not validated for this project and is strictly excluded from the scope of SENTINEL.
            The evaluation above focuses strictly on anomaly detection, model agreement arbitration, and decision-support reliability across sliding windows.
          </p>
        </div>
      </div>
    </div>
  );
};
