/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState, useEffect, useCallback } from 'react';
import { Header, DashboardSection } from './components/Header';
import { StreamControlBar } from './components/StreamControlBar';
import { SensorCard } from './components/SensorCard';
import { InferenceStatusPanel } from './components/InferenceStatusPanel';
import { HumanReviewPanel } from './components/HumanReviewPanel';
import { ModelEvaluationPanel } from './components/ModelEvaluationPanel';
import { RulMonitoringPanel } from './components/RulMonitoringPanel';
import { ConnectionGuideModal } from './components/ConnectionGuideModal';
import { SENSOR_METADATA, SENSOR_LIST } from './services/verifiedBenchmark';
import { sentinelApi, TelemetryMessage } from './services/sentinelApi';
import {
  BackendReviewCase,
  BackendStatus,
  HITLAction,
  HITLDiagnosis,
  SensorId,
  StreamStatusData,
  TelemetrySample,
  WindowInference,
} from './types/sentinel';
import {
  AlertCircle,
  RefreshCw,
  ShieldCheck,
  ShieldAlert,
  Activity,
  Cpu,
  ArrowRight,
  UserCheck,
  AlertTriangle,
} from 'lucide-react';

export default function App() {
  const [activeSection, setActiveSection] = useState<DashboardSection>('overview');
  const [isGuideOpen, setIsGuideOpen] = useState<boolean>(false);

  // Backend state
  const [backendStatus, setBackendStatus] = useState<BackendStatus>({
    isConnected: false,
    endpoint: sentinelApi.getApiUrl(),
    wsEndpoint: sentinelApi.getWsUrl(),
    lastChecked: '',
    details: 'Connecting to backend...',
  });
  const [isWsConnected, setIsWsConnected] = useState<boolean>(false);
  const [isCheckingBackend, setIsCheckingBackend] = useState<boolean>(false);

  // Stream & Experiment state
  const [experiments, setExperiments] = useState<string[]>(['valve1/1.csv']);
  const [selectedExperiment, setSelectedExperiment] = useState<string>('valve1/1.csv');
  const [streamStatus, setStreamStatus] = useState<StreamStatusData | null>(null);
  const [isActionPending, setIsActionPending] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);

  // Live Telemetry & Inferences
  const [currentSample, setCurrentSample] = useState<TelemetrySample | null>(null);
  const [currentInference, setCurrentInference] = useState<WindowInference | null>(null);

  // Rolling history for sparklines per sensor (derived only from live incoming samples)
  const [sensorHistory, setSensorHistory] = useState<Record<SensorId, number[]>>({
    Accelerometer1RMS: [],
    Accelerometer2RMS: [],
    Current: [],
    Pressure: [],
    Temperature: [],
    Thermocouple: [],
    Voltage: [],
    'Volume Flow RateRMS': [],
  });

  // Human Review state
  const [reviewCases, setReviewCases] = useState<BackendReviewCase[]>([]);
  const [isLoadingReviews, setIsLoadingReviews] = useState<boolean>(false);

  // Overview metrics & alert tracking
  const [anomalyCount, setAnomalyCount] = useState<number>(0);
  const [recentAlert, setRecentAlert] = useState<{
    windowIndex: number;
    timestamp: string;
    type: 'ANOMALY' | 'DISAGREEMENT';
    message: string;
  } | null>(null);

  // Check backend status and load initial state
  const checkBackend = useCallback(async () => {
    setIsCheckingBackend(true);
    try {
      const status = await sentinelApi.getStatus();
      setBackendStatus(status);

      if (status.isConnected) {
        // Fetch experiments
        try {
          const exps = await sentinelApi.getExperiments();
          if (exps.length > 0) {
            setExperiments(exps);
            if (!exps.includes(selectedExperiment)) {
              setSelectedExperiment(exps[0]);
            }
          }
        } catch (err) {
          console.warn('Could not load experiments:', err);
        }

        // Fetch stream status if present in status response
        if (status.stream) {
          setStreamStatus(status.stream);
        }

        // Fetch pending reviews
        fetchReviews();
      }
    } finally {
      setIsCheckingBackend(false);
    }
  }, [selectedExperiment]);

  // Fetch pending review cases
  const fetchReviews = useCallback(async () => {
    setIsLoadingReviews(true);
    try {
      const cases = await sentinelApi.getReviews();
      setReviewCases(cases);
    } catch (err) {
      console.warn('Could not load reviews:', err);
    } finally {
      setIsLoadingReviews(false);
    }
  }, []);

  // Initialize and connect WebSocket
  useEffect(() => {
    checkBackend();

    // Register WebSocket callbacks
    sentinelApi.connectWebSocket();

    const unsubConnection = sentinelApi.onConnectionChange((connected) => {
      setIsWsConnected(connected);
    });

    const unsubStatus = sentinelApi.onStreamStatus((status) => {
      setStreamStatus(status);
    });

    const unsubTelemetry = sentinelApi.onTelemetry((msg: TelemetryMessage) => {
      handleIncomingTelemetry(msg);
    });

    return () => {
      unsubConnection();
      unsubStatus();
      unsubTelemetry();
      sentinelApi.disconnectWebSocket();
    };
  }, []);

  // Handle incoming telemetry from WebSocket
  const handleIncomingTelemetry = (msg: TelemetryMessage) => {
    const rawSensors = msg.sensors || msg.telemetry || (msg.data?.sensors ? msg.data.sensors : {});

    const timestamp = msg.timestamp || (msg.data?.timestamp ? msg.data.timestamp : new Date().toLocaleTimeString());
    const windowIndex = msg.window_index ?? msg.current_window ?? (msg.data?.window_index ?? 0);

    // Extract sensor values
    const newValues: Record<SensorId, number | null> = {
      Accelerometer1RMS: rawSensors.Accelerometer1RMS ?? null,
      Accelerometer2RMS: rawSensors.Accelerometer2RMS ?? null,
      Current: rawSensors.Current ?? null,
      Pressure: rawSensors.Pressure ?? null,
      Temperature: rawSensors.Temperature ?? null,
      Thermocouple: rawSensors.Thermocouple ?? null,
      Voltage: rawSensors.Voltage ?? null,
      'Volume Flow RateRMS': rawSensors['Volume Flow RateRMS'] ?? null,
    };

    const newSample: TelemetrySample = {
      timestamp,
      sampleIndex: windowIndex,
      values: newValues,
      groundTruthAnomaly: msg.ground_truth,
    };

    setCurrentSample(newSample);

    // Update rolling sparkline history (up to last 35 points per sensor)
    setSensorHistory((prev) => {
      const updated: Record<SensorId, number[]> = { ...prev };
      for (const id of SENSOR_LIST) {
        const val = newValues[id];
        if (typeof val === 'number') {
          const currentArr = updated[id] || [];
          const nextArr = [...currentArr, val];
          if (nextArr.length > 35) nextArr.shift();
          updated[id] = nextArr;
        }
      }
      return updated;
    });

    // Extract CNN & IF inferences
    const cnnData = msg.cnn || msg.data?.cnn;
    const ifData = msg.isolation_forest || msg.if || msg.data?.isolation_forest || msg.data?.if;
    const agreementData = msg.agreement || msg.data?.agreement;
    const tiebreakerData = msg.tiebreaker || msg.data?.tiebreaker;

    if (cnnData && ifData) {
      const cnnPred = (cnnData.prediction ?? 0) as 0 | 1;
      const ifPred = (ifData.prediction ?? 0) as 0 | 1;

      // Extract probabilities
      const cnnProb = cnnData.anomaly_probability ?? cnnData.probability ?? (cnnPred === 1 ? 0.9 : 0.1);
      const cnnThresh = cnnData.threshold ?? backendStatus.thresholds?.cnn ?? 0.205;

      const ifScore = ifData.decision_score ?? ifData.score ?? 0.0;
      const ifThresh = ifData.threshold ?? backendStatus.thresholds?.isolation_forest ?? 0.0;

      const agreeStatus = agreementData?.status || (cnnPred === ifPred ? 'AGREE' : 'DISAGREE');

      const inference: WindowInference = {
        windowIndex,
        timestamp,
        experiment: streamStatus?.experiment || selectedExperiment,
        caseId: msg.case_id || (typeof msg.decision === 'object' ? msg.decision?.case_id : null),
        cnn: {
          prediction: cnnPred,
          prediction_label: cnnData.prediction_label || (cnnPred === 1 ? 'ANOMALY' : 'NORMAL'),
          anomaly_probability: cnnData.anomaly_probability ?? cnnProb,
          normal_probability: cnnData.normal_probability ?? (1 - cnnProb),
          probability: cnnProb,
          threshold: cnnThresh,
          score: cnnData.score,
          raw_score: cnnData.raw_score,
        },
        isolationForest: {
          prediction: ifPred,
          prediction_label: ifData.prediction_label || (ifPred === 1 ? 'ANOMALY' : 'NORMAL'),
          decision_score: ifScore,
          threshold: ifThresh,
          interpretation: ifData.interpretation,
        },
        agreement: {
          status: agreeStatus === 'AGREE' ? 'AGREE' : 'DISAGREE',
          reason: agreementData?.reason || agreementData?.consensus_rationale,
          is_agreement: agreementData?.is_agreement ?? (agreeStatus === 'AGREE'),
        },
        tiebreaker: tiebreakerData || null,
        finalDecision: msg.final_decision || (typeof msg.decision === 'string' ? msg.decision : msg.decision?.agreement_status) || (agreeStatus === 'AGREE' ? (cnnPred === 1 ? 'ANOMALY' : 'NORMAL') : 'PENDING_REVIEW'),
        groundTruth: msg.ground_truth,
      };

      setCurrentInference(inference);

      // Track anomaly counter & alert state
      const isCurrentAnomaly =
        inference.finalDecision === 'ANOMALY' || cnnPred === 1 || ifPred === 1 || msg.ground_truth === 1;

      if (agreeStatus === 'DISAGREE') {
        fetchReviews();
        setRecentAlert({
          windowIndex,
          timestamp,
          type: 'DISAGREEMENT',
          message: `Model disagreement flagged (CNN=${cnnPred}, IF=${ifPred}). Phase 3 arbitration engaged.`,
        });
      } else if (isCurrentAnomaly) {
        setRecentAlert({
          windowIndex,
          timestamp,
          type: 'ANOMALY',
          message: `Consensus anomaly detected in window #${windowIndex}. Plant alert active.`,
        });
      }

      if (isCurrentAnomaly) {
        setAnomalyCount((c) => c + 1);
      }
    }
  };

  // Stream controls actions
  const handleStartStream = async (options: {
    experiment: string;
    delay_seconds: number;
    max_windows?: number | null;
  }) => {
    setIsActionPending(true);
    setActionError(null);
    setAnomalyCount(0);
    setRecentAlert(null);
    try {
      await sentinelApi.startStream({
        experiment: options.experiment,
        delay_seconds: options.delay_seconds,
        max_windows: options.max_windows,
      });
      // Update optimistic status
      setStreamStatus((prev) => ({
        is_running: true,
        is_paused: false,
        current_window: 0,
        total_windows: options.max_windows || prev?.total_windows || 0,
        completed_windows: 0,
        experiment: options.experiment,
      }));
    } catch (err: any) {
      setActionError(`Start stream failed: ${err.message || 'Unknown error'}`);
    } finally {
      setIsActionPending(false);
    }
  };

  const handlePauseStream = async () => {
    setIsActionPending(true);
    setActionError(null);
    try {
      await sentinelApi.pauseStream();
      setStreamStatus((prev) => (prev ? { ...prev, is_paused: true } : null));
    } catch (err: any) {
      setActionError(`Pause failed: ${err.message}`);
    } finally {
      setIsActionPending(false);
    }
  };

  const handleResumeStream = async () => {
    setIsActionPending(true);
    setActionError(null);
    try {
      await sentinelApi.resumeStream();
      setStreamStatus((prev) => (prev ? { ...prev, is_paused: false } : null));
    } catch (err: any) {
      setActionError(`Resume failed: ${err.message}`);
    } finally {
      setIsActionPending(false);
    }
  };

  const handleStopStream = async () => {
    setIsActionPending(true);
    setActionError(null);
    try {
      await sentinelApi.stopStream();
      setStreamStatus((prev) => (prev ? { ...prev, is_running: false, is_paused: false } : null));
    } catch (err: any) {
      setActionError(`Stop failed: ${err.message}`);
    } finally {
      setIsActionPending(false);
    }
  };

  const handleResetStream = async () => {
    setIsActionPending(true);
    setActionError(null);
    setAnomalyCount(0);
    setRecentAlert(null);
    try {
      await sentinelApi.resetStream();
      setStreamStatus(null);
      setCurrentSample(null);
      setCurrentInference(null);
      setSensorHistory({
        Accelerometer1RMS: [],
        Accelerometer2RMS: [],
        Current: [],
        Pressure: [],
        Temperature: [],
        Thermocouple: [],
        Voltage: [],
        'Volume Flow RateRMS': [],
      });
    } catch (err: any) {
      setActionError(`Reset failed: ${err.message}`);
    } finally {
      setIsActionPending(false);
    }
  };

  // Human Review resolver
  const handleResolveReviewCase = async (
    caseId: string,
    action: HITLAction,
    overrideDiagnosis?: HITLDiagnosis,
    resolution?: string
  ) => {
    await sentinelApi.resolveReview(caseId, {
      action,
      override_diagnosis: overrideDiagnosis,
      resolution,
    });
    // Refresh queue from server
    await fetchReviews();
    return {
      success: true,
      message: `Action "${action}" submitted to server. Case ${caseId} resolved.`,
    };
  };

  const pendingReviewCount = reviewCases.filter((c) => c.status === 'PENDING').length;
  const isAnomalyWindow = currentInference?.finalDecision === 'ANOMALY' || currentSample?.groundTruthAnomaly === 1;

  return (
    <div className="min-h-screen bg-[#0b0f17] text-slate-100 flex flex-col font-sans selection:bg-blue-600 selection:text-white">
      {/* Header with connection status */}
      <Header
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        pendingReviewCount={pendingReviewCount}
        onOpenGuide={() => setIsGuideOpen(true)}
        isBackendConnected={backendStatus.isConnected}
        isWsConnected={isWsConnected}
        apiUrl={sentinelApi.getApiUrl()}
        onSaveApiUrl={(url) => {
          sentinelApi.setApiUrl(url);
          checkBackend();
        }}
        onCheckBackend={checkBackend}
        isCheckingBackend={isCheckingBackend}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">
        {/* Backend Disconnected Standby Notice (When offline) */}
        {!backendStatus.isConnected && (
          <div className="p-4 rounded-xl bg-slate-900 border border-amber-500/30 shadow-md">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
              <div className="flex items-start gap-3">
                <AlertCircle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    FastAPI Backend Offline at {sentinelApi.getApiUrl()}
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5 leading-relaxed">
                    The dashboard is waiting for your local Python server on port 8000.
                    If previewing inside a remote HTTPS browser, local browser security may restrict unencrypted <code className="text-slate-300 font-mono">127.0.0.1</code> requests.
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2 self-end sm:self-auto shrink-0">
                <button
                  onClick={() => setIsGuideOpen(true)}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition-colors"
                >
                  Run Instructions
                </button>
                <button
                  onClick={checkBackend}
                  disabled={isCheckingBackend}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isCheckingBackend ? 'animate-spin' : ''}`} />
                  <span>Retry Connection</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Action Error Banner */}
        {actionError && (
          <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300 flex items-center justify-between">
            <span>{actionError}</span>
            <button onClick={() => setActionError(null)} className="text-slate-400 hover:text-white">
              Dismiss
            </button>
          </div>
        )}

        {/* Section 1: Overview */}
        {activeSection === 'overview' && (
          <div className="space-y-6 animate-in fade-in duration-150">
            {/* High-Level System Status & KPI Summary */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {/* KPI 1: Overall System Status */}
              <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 shadow-sm flex flex-col justify-between">
                <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
                  <span className="font-semibold uppercase tracking-wider">System Status</span>
                  {isAnomalyWindow ? (
                    <ShieldAlert className="w-4 h-4 text-rose-400" />
                  ) : backendStatus.isConnected ? (
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                  ) : (
                    <Activity className="w-4 h-4 text-slate-500" />
                  )}
                </div>
                <div>
                  <div
                    className={`text-base sm:text-lg font-bold font-mono ${
                      !backendStatus.isConnected
                        ? 'text-slate-400'
                        : isAnomalyWindow
                        ? 'text-rose-400'
                        : streamStatus?.is_running
                        ? 'text-emerald-400'
                        : 'text-blue-400'
                    }`}
                  >
                    {!backendStatus.isConnected
                      ? 'OFFLINE'
                      : isAnomalyWindow
                      ? 'ANOMALY DETECTED'
                      : streamStatus?.is_running
                      ? streamStatus.is_paused
                        ? 'PAUSED'
                        : 'STREAMING LIVE'
                      : 'READY / STANDBY'}
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    {!backendStatus.isConnected
                      ? 'Backend server not responding'
                      : streamStatus?.is_running
                      ? `Processing window #${streamStatus.current_window ?? currentSample?.sampleIndex ?? 0}`
                      : 'Awaiting SKAB stream replay'}
                  </p>
                </div>
              </div>

              {/* KPI 2: Anomaly Count */}
              <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 shadow-sm flex flex-col justify-between">
                <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
                  <span className="font-semibold uppercase tracking-wider">Anomalies Detected</span>
                  <AlertTriangle
                    className={`w-4 h-4 ${anomalyCount > 0 ? 'text-amber-400' : 'text-slate-500'}`}
                  />
                </div>
                <div>
                  <div className="text-base sm:text-lg font-bold font-mono text-white">
                    {anomalyCount} <span className="text-xs font-normal text-slate-400">Windows</span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    {currentInference?.finalDecision
                      ? `Latest Window: ${currentInference.finalDecision}`
                      : 'Session anomaly counter'}
                  </p>
                </div>
              </div>

              {/* KPI 3: Pending Human Reviews */}
              <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 shadow-sm flex flex-col justify-between">
                <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
                  <span className="font-semibold uppercase tracking-wider">Pending Reviews</span>
                  <UserCheck
                    className={`w-4 h-4 ${pendingReviewCount > 0 ? 'text-amber-400' : 'text-slate-500'}`}
                  />
                </div>
                <div>
                  <div className="flex items-baseline justify-between">
                    <span className="text-base sm:text-lg font-bold font-mono text-white">
                      {pendingReviewCount} <span className="text-xs font-normal text-slate-400">Cases</span>
                    </span>
                    {pendingReviewCount > 0 && (
                      <button
                        onClick={() => setActiveSection('review')}
                        className="text-[11px] text-amber-400 hover:text-amber-300 font-medium flex items-center gap-0.5"
                      >
                        Inspect <ArrowRight className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    {pendingReviewCount > 0
                      ? 'Disagreements awaiting arbitration'
                      : 'All review cases resolved'}
                  </p>
                </div>
              </div>

              {/* KPI 4: Active Models & Pipeline */}
              <div className="p-4 rounded-xl bg-slate-900/90 border border-slate-800 shadow-sm flex flex-col justify-between">
                <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
                  <span className="font-semibold uppercase tracking-wider">Model Pipeline</span>
                  <Cpu className="w-4 h-4 text-blue-400" />
                </div>
                <div>
                  <div className="text-base sm:text-lg font-bold font-mono text-white">
                    CNN &amp; IF Active
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1 font-mono">
                    CNN: {backendStatus.thresholds?.cnn?.toFixed(3) ?? '0.205'} · IF:{' '}
                    {backendStatus.thresholds?.isolation_forest?.toFixed(1) ?? '0.0'}
                  </p>
                </div>
              </div>
            </div>

            {/* Recent Alert Banner (When anomaly or disagreement active) */}
            {recentAlert && (
              <div
                className={`p-3.5 rounded-xl border flex items-center justify-between gap-3 text-xs ${
                  recentAlert.type === 'DISAGREEMENT'
                    ? 'bg-amber-950/30 border-amber-500/40 text-amber-200'
                    : 'bg-rose-950/30 border-rose-500/40 text-rose-200'
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <AlertTriangle
                    className={`w-4 h-4 shrink-0 ${
                      recentAlert.type === 'DISAGREEMENT' ? 'text-amber-400' : 'text-rose-400'
                    }`}
                  />
                  <div>
                    <span className="font-bold uppercase tracking-wider mr-2 font-mono text-[11px]">
                      {recentAlert.type}:
                    </span>
                    <span>{recentAlert.message}</span>
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    onClick={() => setActiveSection('anomaly')}
                    className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-medium flex items-center gap-1 transition-colors"
                  >
                    <span>View Anomaly Details</span>
                    <ArrowRight className="w-3 h-3" />
                  </button>
                  <button
                    onClick={() => setRecentAlert(null)}
                    className="text-slate-400 hover:text-white px-1"
                    title="Dismiss alert"
                  >
                    ✕
                  </button>
                </div>
              </div>
            )}

            {/* Stream Control Bar */}
            <StreamControlBar
              experiments={experiments}
              selectedExperiment={selectedExperiment}
              onSelectExperiment={setSelectedExperiment}
              streamStatus={streamStatus}
              currentTimestamp={currentSample?.timestamp}
              onStart={handleStartStream}
              onPause={handlePauseStream}
              onResume={handleResumeStream}
              onStop={handleStopStream}
              onReset={handleResetStream}
              isActionPending={isActionPending}
              isBackendConnected={backendStatus.isConnected}
            />

            {/* 8 Sensor Cards Grid (4 x 2 on desktop) */}
            <div>
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <h2 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                    Industrial Telemetry Stream (8 Sensors)
                  </h2>
                  <span className="text-xs text-slate-400">· Real-Time SKAB Array</span>
                </div>
                <div className="text-xs text-slate-400 font-mono">
                  {currentSample?.timestamp ? `Live: ${currentSample.timestamp}` : 'Awaiting stream start...'}
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                {SENSOR_LIST.map((sensorId) => {
                  const meta = SENSOR_METADATA[sensorId];
                  const val = currentSample?.values[sensorId];
                  const history = sensorHistory[sensorId] || [];

                  return (
                    <SensorCard
                      key={sensorId}
                      meta={meta}
                      currentValue={val}
                      history={history}
                      isAnomaly={isAnomalyWindow}
                    />
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* Section 2: Anomaly Detection */}
        {activeSection === 'anomaly' && (
          <div className="space-y-6 animate-in fade-in duration-150">
            <InferenceStatusPanel
              inference={currentInference}
              onNavigateToReview={() => setActiveSection('review')}
              cnnThreshold={backendStatus.thresholds?.cnn ?? 0.205}
              ifThreshold={backendStatus.thresholds?.isolation_forest ?? 0.0}
            />
          </div>
        )}

        {/* Section 3: RUL */}
        {activeSection === 'rul' && (
          <div className="animate-in fade-in duration-150">
            <RulMonitoringPanel />
          </div>
        )}

        {/* Section 4: Human Review */}
        {activeSection === 'review' && (
          <div className="animate-in fade-in duration-150">
            <HumanReviewPanel
              cases={reviewCases}
              onResolveCase={handleResolveReviewCase}
              onRefreshReviews={fetchReviews}
              isLoading={isLoadingReviews}
              isBackendConnected={backendStatus.isConnected}
            />
          </div>
        )}

        {/* Section 5: Model Evaluation */}
        {activeSection === 'evaluation' && (
          <div className="animate-in fade-in duration-150">
            <ModelEvaluationPanel />
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-900 bg-slate-950/80 py-4 mt-auto">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-400 gap-2">
          <div>
            SENTINEL: An Intelligent Predictive Maintenance System for Industrial IoT
          </div>
          <div className="flex items-center gap-4 text-[11px] font-mono">
            <span>FastAPI: {sentinelApi.getApiUrl()}</span>
            <span>·</span>
            <span>CNN Threshold ~0.205</span>
            <span>·</span>
            <span>IF Threshold 0.0</span>
          </div>
        </div>
      </footer>

      {/* System Guide Modal */}
      <ConnectionGuideModal
        isOpen={isGuideOpen}
        onClose={() => setIsGuideOpen(false)}
        apiUrl={sentinelApi.getApiUrl()}
      />
    </div>
  );
}
