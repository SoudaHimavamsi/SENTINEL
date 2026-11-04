import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, Activity, Play, RefreshCw, ShieldCheck } from 'lucide-react';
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
      const [nextStatus, catalog] = await Promise.all([
        sentinelApi.getRulStatus(),
        sentinelApi.getFd004Replay(),
      ]);
      setStatus(nextStatus);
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

  const selectEngine = async (value: number) => {
    setEngineId(value);
    setError(null);
    setReplayMessage(null);
    await startSimulation(value);
  };

  useEffect(() => {
    if (!isSimulating || !simulationObservations.length || simulationIndex >= simulationObservations.length) {
      if (simulationIndex >= simulationObservations.length && simulationObservations.length) {
        setIsSimulating(false);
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
        setError(err?.message || 'FD004 simulation step failed.');
      } finally {
        simulationBusy.current = false;
      }
    }, 1200);

    return () => window.clearTimeout(timer);
  }, [engineId, isSimulating, simulationIndex, simulationObservations]);

  const latestForecast = events.find((event) => event.kind === 'forecast');
  const forecast = latestForecast?.payload.predictions ?? [];
  const uncertainty = latestForecast?.payload.uncertainty;
  const latestPrediction = events.find(
    (event) => typeof event.payload.predicted_rul === 'number'
  );
  const latestRul = latestPrediction?.payload.predicted_rul ?? forecast[0];
  const latestTimestamp = latestPrediction?.timestamp ?? latestForecast?.timestamp;
  const rulCap = status?.metadata?.rul_cap ?? 125;
  const remainingPercent =
    typeof latestRul === 'number' ? clampPercent((latestRul / rulCap) * 100) : null;
  const historySeries = useMemo(
    () =>
      events
        .filter((event) => event.kind === 'forecast' || event.kind === 'prediction')
        .map((event) => ({
          timestamp: event.timestamp,
          value: event.payload.predicted_rul ?? event.payload.predictions?.[0],
        }))
        .filter((point): point is { timestamp: string; value: number } =>
          typeof point.value === 'number'
        )
        .reverse(),
    [events]
  );

  const chartPoints = (values: number[], width: number, height: number) => {
    if (values.length < 2) return '';
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min || 1;
    return values
      .map((value, index) => {
        const x = (index / (values.length - 1)) * width;
        const y = height - ((value - min) / range) * (height - 12) - 6;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <div className="space-y-4">
      <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-blue-400" />
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              RUL Monitoring
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            NASA C-MAPSS FD004 remaining-life forecasting, isolated from SKAB anomaly telemetry.
          </p>
        </div>
        <button
          onClick={refresh}
          className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700"
          aria-label="Refresh RUL"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">
          {error}
        </div>
      )}

      <div className="p-4 rounded-xl bg-slate-900 border border-blue-500/30 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-xs font-semibold text-white">NASA C-MAPSS FD004</div>
            <div className="text-[11px] text-slate-400 mt-1">
              FD004_replay.csv · 50-cycle rolling window · one cycle advances every 1.2 seconds
            </div>
          </div>
          <span className="text-[11px] font-mono text-slate-300">
            {status?.available ? 'Model ready' : 'Model unavailable'}
          </span>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs text-slate-400">
            Component / engine
            <select
              value={engineId}
              onChange={(event) => selectEngine(Number(event.target.value))}
              disabled={isReplaying || isLoadingHistory || !engineIds.length}
              className="block mt-1 rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-sm text-white"
            >
              {engineIds.map((id) => <option key={id} value={id}>Engine {id}</option>)}
            </select>
          </label>
          <button
            onClick={() => startSimulation()}
            disabled={isReplaying || isSimulating || !status?.available || !engineIds.length}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-500 px-4 py-2 text-xs font-semibold text-white disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {isReplaying ? 'Analyzing engine...' : isSimulating ? 'Simulation running...' : 'Run FD004 Simulation'}
          </button>
        </div>
        {replayMessage && <div className="text-xs text-emerald-300">{replayMessage}</div>}
      </div>

      {!status?.available && (
        <div className="p-4 rounded-xl bg-slate-900 border border-amber-500/30 text-sm text-amber-200 flex gap-3">
          <AlertCircle className="w-5 h-5 shrink-0" />
          <div>
            <div className="font-semibold">
              {status?.status === 'artifact_missing'
                ? 'RUL artifact missing'
                : status?.status === 'initialization_failed'
                  ? 'RUL initialization failed'
                  : 'RUL disabled by configuration'}
            </div>
            <div className="mt-1">{status?.reason || 'RUL is not configured.'}</div>
          </div>
        </div>
      )}

      {status?.available && (
        <>
          <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
              <div className="flex items-start justify-between">
                <div>
                  <div className="text-xs text-slate-400">Engine {engineId} estimated remaining life</div>
                  <div className="text-4xl font-semibold text-white mt-2">
                    {typeof latestRul === 'number' ? `${latestRul.toFixed(1)} cycles` : '--'}
                  </div>
                  <div className="text-xs text-slate-500 mt-1">{formatTimestamp(latestTimestamp)}</div>
                </div>
                <ShieldCheck className="w-5 h-5 text-emerald-400" />
              </div>
              <div className="mt-5">
                <div className="flex justify-between text-xs text-slate-400 mb-2">
                  <span>Remaining vs FD004 RUL cap ({rulCap} cycles)</span>
                  <span>{remainingPercent === null ? '--' : `${remainingPercent.toFixed(0)}%`}</span>
                </div>
                <div className="h-3 rounded-full bg-slate-950 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-blue-500 transition-all"
                    style={{ width: `${remainingPercent ?? 0}%` }}
                  />
                </div>
                <div className="text-[11px] text-slate-500 mt-2">
                  This percentage is normalized to the FD004 configured RUL cap; it is not a measured total-life percentage.
                </div>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800">
              <div className="text-xs text-slate-400">Forecast summary</div>
              <div className="grid grid-cols-2 gap-3 mt-4">
                <div className="rounded-lg bg-slate-950 p-3">
                  <div className="text-[10px] text-slate-500">Horizon</div>
                  <div className="text-xl text-blue-300 mt-1">{forecast.length || '--'} cycles</div>
                </div>
                <div className="rounded-lg bg-slate-950 p-3">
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
