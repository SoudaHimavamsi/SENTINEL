import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Activity, Play, Pause, RotateCcw, RefreshCw, ShieldCheck } from 'lucide-react';
import { sentinelApi } from '../services/sentinelApi';
import { RulHistoryEvent, RulStatusResponse } from '../types/sentinel';

const formatTimestamp = (value?: string) => {
  if (!value) return 'No prediction history';
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
};

const clampPercent = (value: number) => Math.max(0, Math.min(100, value));

export const RulMonitoringPanel: React.FC = () => {
  const [status, setStatus] = useState<RulStatusResponse | null>(null);
  const [events, setEvents] = useState<RulHistoryEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [engineIds, setEngineIds] = useState<number[]>([]);
  const [engineId, setEngineId] = useState(1);
  const [isReplaying, setIsReplaying] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const [replayMessage, setReplayMessage] = useState<string | null>(null);
  const [simulationObservations, setSimulationObservations] = useState<Array<{
    asset_id: string;
    timestamp: string;
    source_dataset: string;
    sensor_values: Record<string, number>;
    sequence_id: string;
  }>>([]);
  const [simulationIndex, setSimulationIndex] = useState(0);
  const [isSimulating, setIsSimulating] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const simulationBusy = useRef(false);

  const loadHistory = async (selectedEngine: number) => {
    setIsLoadingHistory(true);
    try {
      setEvents(await sentinelApi.getRulHistory(selectedEngine, 100));
    } finally {
      setIsLoadingHistory(false);
    }
  };

  const refresh = async () => {
    setError(null);
    try {
      // First fetch status; use current engineId to filter replay catalog
      const nextStatus = await sentinelApi.getRulStatus();
      setStatus(nextStatus);
      // Fetch engine catalog using a lightweight filtered call (engine 1 by default)
      // This avoids loading all 41 K observations on initial mount.
      const catalog = await sentinelApi.getFd004Replay(engineId);
      setEngineIds(catalog.engine_ids);
      const selectedEngine = catalog.engine_ids.includes(engineId)
        ? engineId
        : (catalog.engine_ids[0] ?? 1);
      setEngineId(selectedEngine);
      if (nextStatus.available) await loadHistory(selectedEngine);
      else setEvents([]);
    } catch (err: any) {
      setError(err?.message || 'Unable to load RUL status.');
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  const startSimulation = async (selectedEngine = engineId) => {
    setIsSimulating(false);
    setIsPaused(false);
    setIsReplaying(true);
    setError(null);
    setReplayMessage(null);
    try {
      if (!status?.available) throw new Error('RUL model is not ready.');
      const replay = await sentinelApi.getFd004Replay(selectedEngine);
      if (!replay.observations.length) {
        throw new Error(`No FD004 observations found for engine ${selectedEngine}.`);
      }
      await sentinelApi.resetRulSimulation(selectedEngine);
      setSimulationObservations(replay.observations);
      setSimulationIndex(0);
      setIsSimulating(true);
      setReplayMessage(
        `Simulation started: ${replay.observations.length} cycles loaded for engine ${selectedEngine}.`
      );
    } catch (err: any) {
      setError(err?.message || 'FD004 replay failed.');
    } finally {
      setIsReplaying(false);
    }
  };

  const pauseSimulation = () => {
    setIsSimulating(false);
    setIsPaused(true);
    setReplayMessage(`Simulation paused at cycle ${simulationIndex} of ${simulationObservations.length}.`);
  };

  const resumeSimulation = () => {
    if (!simulationObservations.length || simulationIndex >= simulationObservations.length) {
      startSimulation(engineId);
      return;
    }
    setIsPaused(false);
    setIsSimulating(true);
    setReplayMessage(`Resuming engine ${engineId} simulation (cycle ${simulationIndex + 1} of ${simulationObservations.length}).`);
  };

  const resetSimulation = async () => {
    setIsSimulating(false);
    setIsPaused(false);
    setSimulationIndex(0);
    setSimulationObservations([]);
    setError(null);
    try {
      await sentinelApi.resetRulSimulation(engineId);
      await loadHistory(engineId);
      setReplayMessage(`Engine ${engineId} rolling window reset.`);
    } catch (err: any) {
      setError(err?.message || 'Failed to reset simulation.');
    }
  };

  const selectEngine = async (value: number) => {
    setEngineId(value);
    setIsSimulating(false);
    setIsPaused(false);
    setSimulationIndex(0);
    setSimulationObservations([]);
    setError(null);
    setReplayMessage(null);
    await loadHistory(value);
  };

  useEffect(() => {
    if (!isSimulating || !simulationObservations.length || simulationIndex >= simulationObservations.length) {
      if (simulationIndex >= simulationObservations.length && simulationObservations.length) {
        setIsSimulating(false);
        setIsPaused(false);
        setReplayMessage(`Simulation complete: ${simulationObservations.length} cycles processed for engine ${engineId}.`);
      }
      return;
    }

    const timer = window.setTimeout(async () => {
      if (simulationBusy.current) return;
      simulationBusy.current = true;
      try {
        await sentinelApi.stepRulSimulation({
          engine_id: engineId,
          observation: simulationObservations[simulationIndex],
          horizon: 5,
          mc_samples: 30,
        });
        await loadHistory(engineId);
        setSimulationIndex((current) => current + 1);
        setReplayMessage(
          `Simulating engine ${engineId}: cycle ${simulationIndex + 1} of ${simulationObservations.length}.`
        );
      } catch (err: any) {
        setIsSimulating(false);
        setIsPaused(false);
        setError(err?.message || 'FD004 simulation step failed.');
      } finally {
        simulationBusy.current = false;
      }
    }, 1200);

    return () => window.clearTimeout(timer);
  }, [engineId, isSimulating, simulationIndex, simulationObservations]);

  const latestForecast = events.find((event) => event.kind === 'forecast');
  const latestPrediction = events.find((event) => event.kind === 'prediction');
  const forecast = latestForecast?.payload.predictions ?? [];
  const uncertainty = latestForecast?.payload.uncertainty;
  const latestRul = latestForecast?.payload.predictions?.[0]
    ?? latestPrediction?.payload.predicted_rul
    ?? null;
  const rulCap = status?.metadata?.rul_cap ?? 125;
  const remainingPercent = latestRul !== null ? clampPercent((latestRul / rulCap) * 100) : null;

  const historySeries = useMemo(() => {
    return events
      .slice()
      .reverse()
      .map((event) => {
        const val = event.payload.predicted_rul ?? event.payload.predictions?.[0];
        return {
          timestamp: event.timestamp,
          value: typeof val === 'number' ? val : 0,
        };
      })
      .filter((point) => point.value > 0);
  }, [events]);

  const chartPoints = (values: number[], width: number, height: number) => {
    if (values.length < 2) return '';
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min || 1;
    return values
      .map((value, index) => {
        const x = (index / (values.length - 1)) * width;
        const y = height - ((value - min) / range) * (height - 20) - 10;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <div className="space-y-6">
      <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              Remaining Useful Life (RUL)
            </h2>
            <span className="text-xs text-slate-400">· NASA C-MAPSS FD004</span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            FD004 multi-condition run-to-failure telemetry paired with the trained PyTorch LSTM RUL model.
          </p>
        </div>

        <div className="flex items-center gap-2 self-start md:self-auto">
          <label className="text-xs text-slate-400 flex items-center gap-2">
            <span>Engine:</span>
            <select
              value={engineId}
              onChange={(e) => selectEngine(Number(e.target.value))}
              disabled={isSimulating}
              className="bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-blue-500 disabled:opacity-50"
            >
              {engineIds.map((id) => (
                <option key={id} value={id}>
                  Engine {id}
                </option>
              ))}
            </select>
          </label>

          {/* Simulation Controls: Start / Pause / Resume / Reset */}
          {!isSimulating && !isPaused && (
            <button
              onClick={() => startSimulation(engineId)}
              disabled={!status?.available || isReplaying}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              <span>Start Simulation</span>
            </button>
          )}

          {isSimulating && (
            <button
              onClick={pauseSimulation}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-xs font-semibold transition-colors"
            >
              <Pause className="w-3.5 h-3.5" />
              <span>Pause</span>
            </button>
          )}

          {!isSimulating && isPaused && (
            <button
              onClick={resumeSimulation}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition-colors"
            >
              <Play className="w-3.5 h-3.5" />
              <span>Resume</span>
            </button>
          )}

          <button
            onClick={resetSimulation}
            disabled={!status?.available || isReplaying}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors disabled:opacity-50"
            title="Reset Engine Simulation"
          >
            <RotateCcw className="w-4 h-4" />
          </button>

          <button
            onClick={refresh}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors"
            title="Refresh RUL Status"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {replayMessage && (
        <div className="p-3.5 rounded-xl bg-blue-500/10 border border-blue-500/30 text-blue-300 text-xs flex items-center gap-2">
          <Activity className="w-4 h-4 shrink-0 animate-spin" />
          <span>{replayMessage}</span>
        </div>
      )}

      {!status?.available && (
        <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-300 text-xs">
          RUL model is unavailable. Artifact status: {status?.status ?? 'unknown'}. {status?.reason}
        </div>
      )}

      {status?.available && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 flex flex-col justify-between">
              <div>
                <div className="text-xs text-slate-400">Model Status</div>
                <div className="flex items-center gap-2 mt-2">
                  <ShieldCheck className="w-4 h-4 text-emerald-400" />
                  <span className="text-sm font-semibold text-emerald-400 capitalize">
                    {status.status}
                  </span>
                </div>
              </div>
              <div className="mt-4 text-[11px] text-slate-500 space-y-1">
                <div>Dataset: {status.metadata?.dataset ?? 'NASA C-MAPSS FD004'}</div>
                <div>Features: {status.metadata?.feature_names?.length ?? 24} channels</div>
                <div>Window: {status.metadata?.window_size ?? 50} cycles</div>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 flex flex-col justify-between">
              <div>
                <div className="text-xs text-slate-400">Current Remaining Life</div>
                <div className="text-3xl font-bold font-mono text-white mt-2">
                  {latestRul !== null ? `${latestRul.toFixed(1)} cycles` : 'Awaiting simulation'}
                </div>
              </div>
              <div className="mt-4">
                <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                  <span>Capacity remaining</span>
                  <span>{remainingPercent !== null ? `${remainingPercent.toFixed(0)}%` : '--'}</span>
                </div>
                <div className="h-2 rounded-full bg-slate-950 overflow-hidden">
                  <div
                    className="h-full bg-blue-500 transition-all duration-500"
                    style={{ width: `${remainingPercent ?? 0}%` }}
                  />
                </div>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
              <div className="text-xs text-slate-400">Prediction metadata</div>
              <div className="grid grid-cols-2 gap-2 mt-3">
                <div className="rounded-lg bg-slate-950 p-2.5">
                  <div className="text-[10px] text-slate-500">RUL Cap</div>
                  <div className="text-xl text-white mt-1">{rulCap}</div>
                </div>
                <div className="rounded-lg bg-slate-950 p-2.5">
                  <div className="text-[10px] text-slate-500">Uncertainty</div>
                  <div className="text-xl text-blue-300 mt-1">
                    {uncertainty?.confidence ? `${(uncertainty.confidence * 100).toFixed(0)}%` : '--'}
                  </div>
                </div>
              </div>
              <div className="text-[11px] text-slate-500 mt-4">
                Model: {status.metadata?.model_type ?? 'RUL'} · Engine {engineId}
              </div>
            </div>
          </div>

          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="flex items-center justify-between mb-3">
              <div>
                <div className="text-xs text-slate-400">Near-term RUL forecast</div>
                <div className="text-[11px] text-slate-500">Predicted cycles remaining at each future offset</div>
              </div>
              {forecast.length > 1 && <span className="text-[11px] text-slate-500">+1 to +{forecast.length}</span>}
            </div>
            {forecast.length ? (
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                {forecast.map((value, index) => (
                  <div key={index} className="rounded-lg bg-slate-950 p-3">
                    <div className="text-[10px] text-slate-500">Cycle +{latestForecast?.payload.offsets?.[index] ?? index + 1}</div>
                    <div className="text-lg text-blue-300 mt-1">{value.toFixed(1)}</div>
                    {uncertainty?.lower?.[index] !== undefined && (
                      <div className="text-[10px] text-slate-500 mt-1">
                        {uncertainty.lower[index].toFixed(1)}–{uncertainty.upper?.[index]?.toFixed(1)} cycles
                      </div>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-sm text-slate-500">Run an FD004 analysis to generate a forecast.</div>
            )}
          </div>

          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="flex items-center justify-between mb-3">
              <div>
                <div className="text-xs text-slate-400">Engine {engineId} RUL trend</div>
                <div className="text-[11px] text-slate-500">Stored FD004 predictions for the selected engine</div>
              </div>
              <span className="text-[11px] text-slate-500">{historySeries.length} recorded points</span>
            </div>
            {historySeries.length > 1 ? (
              <svg viewBox="0 0 800 180" className="w-full h-48" role="img" aria-label="RUL trend chart">
                <line x1="0" y1="160" x2="800" y2="160" stroke="#334155" />
                <polyline
                  fill="none"
                  stroke="#60a5fa"
                  strokeWidth="3"
                  points={chartPoints(historySeries.map((point) => point.value), 800, 160)}
                />
                <text x="8" y="18" fill="#94a3b8" fontSize="12">
                  {Math.max(...historySeries.map((point) => point.value)).toFixed(1)} cycles
                </text>
                <text x="8" y="174" fill="#64748b" fontSize="12">
                  {Math.min(...historySeries.map((point) => point.value)).toFixed(1)} cycles
                </text>
              </svg>
            ) : (
              <div className="h-48 flex items-center justify-center text-sm text-slate-500">
                {isLoadingHistory ? 'Loading engine history...' : 'Run analysis again to build the trend chart.'}
              </div>
            )}
          </div>

          <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
            <div className="flex items-center justify-between mb-3">
              <div className="text-xs text-slate-400">Recent engine {engineId} predictions</div>
              <div className="text-[11px] text-slate-500">Newest first</div>
            </div>
            {events.length ? (
              <div className="space-y-2 max-h-64 overflow-auto">
                {events.slice(0, 12).map((event) => (
                  <div key={event.event_id ?? `${event.engine_id}-${event.timestamp}`} className="grid grid-cols-[1fr_auto_auto] gap-3 items-center text-xs">
                    <span className="font-mono text-slate-400">{formatTimestamp(event.timestamp)}</span>
                    <span className="text-slate-500">{event.kind}</span>
                    <span className="font-mono text-blue-300">
                      {(event.payload.predicted_rul ?? event.payload.predictions?.[0] ?? 0).toFixed(1)} cycles
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-sm text-slate-500">No predictions stored for engine {engineId}.</div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
export default RulMonitoringPanel;
