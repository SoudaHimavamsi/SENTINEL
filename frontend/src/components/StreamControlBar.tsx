/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import {
  Play,
  Pause,
  Square,
  RotateCcw,
  Database,
  Info,
  Clock,
  Layers,
} from 'lucide-react';
import { StreamStatusData } from '../types/sentinel';

interface StreamControlBarProps {
  experiments: string[];
  selectedExperiment: string;
  onSelectExperiment: (exp: string) => void;
  streamStatus: StreamStatusData | null;
  currentTimestamp?: string;
  onStart: (options: { experiment: string; delay_seconds: number; max_windows?: number | null }) => Promise<void>;
  onPause: () => Promise<void>;
  onResume: () => Promise<void>;
  onStop: () => Promise<void>;
  onReset: () => Promise<void>;
  isActionPending: boolean;
  isBackendConnected: boolean;
}

export const StreamControlBar: React.FC<StreamControlBarProps> = ({
  experiments,
  selectedExperiment,
  onSelectExperiment,
  streamStatus,
  currentTimestamp,
  onStart,
  onPause,
  onResume,
  onStop,
  onReset,
  isActionPending,
  isBackendConnected,
}) => {
  const [replayMode, setReplayMode] = useState<'10_windows' | 'full'>('10_windows');
  const [delaySeconds, setDelaySeconds] = useState<number>(0.5);

  const isRunning = streamStatus?.is_running ?? false;
  const isPaused = streamStatus?.is_paused ?? false;
  const currentWindow = streamStatus?.current_window ?? 0;
  const totalWindows = streamStatus?.total_windows ?? (replayMode === '10_windows' ? 10 : 0);
  const completedWindows = streamStatus?.completed_windows ?? currentWindow;

  const handlePlayOrResume = async () => {
    if (!isBackendConnected) return;

    if (isRunning && isPaused) {
      await onResume();
    } else if (!isRunning) {
      await onStart({
        experiment: selectedExperiment,
        delay_seconds: delaySeconds,
        max_windows: replayMode === '10_windows' ? 10 : null,
      });
    }
  };

  return (
    <div className="w-full bg-slate-900/90 border border-slate-800 rounded-xl p-4 shadow-md">
      <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-4">
        {/* Left: Experiment Selection & Replay Mode */}
        <div className="flex flex-wrap items-center gap-3">
          {/* Experiment Select */}
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5 text-blue-400" />
              Experiment:
            </span>
            <select
              value={selectedExperiment}
              onChange={(e) => onSelectExperiment(e.target.value)}
              disabled={isRunning || !isBackendConnected}
              className="bg-slate-950 border border-slate-700 text-slate-100 text-xs font-mono font-medium rounded-lg px-2.5 py-1.5 focus:outline-hidden focus:border-blue-500 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {experiments.length > 0 ? (
                experiments.map((exp) => (
                  <option key={exp} value={exp}>
                    {exp}
                  </option>
                ))
              ) : (
                <option value="valve1/1.csv">valve1/1.csv</option>
              )}
            </select>
          </div>

          {/* Replay Mode: 10 Windows vs Full */}
          <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs font-mono">
            <button
              type="button"
              onClick={() => setReplayMode('10_windows')}
              disabled={isRunning || !isBackendConnected}
              className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                replayMode === '10_windows'
                  ? 'bg-blue-600 text-white font-semibold'
                  : 'text-slate-400 hover:text-slate-200'
              } disabled:opacity-50`}
            >
              10-Window Test
            </button>
            <button
              type="button"
              onClick={() => setReplayMode('full')}
              disabled={isRunning || !isBackendConnected}
              className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                replayMode === 'full'
                  ? 'bg-blue-600 text-white font-semibold'
                  : 'text-slate-400 hover:text-slate-200'
              } disabled:opacity-50`}
            >
              Full Replay
            </button>
          </div>

          {/* Pace / Delay Seconds */}
          <div className="flex items-center gap-1.5 text-xs text-slate-400 pl-2 border-l border-slate-800">
            <Clock className="w-3.5 h-3.5 text-slate-500" />
            <span className="text-[11px]">Interval:</span>
            <select
              value={delaySeconds}
              onChange={(e) => setDelaySeconds(Number(e.target.value))}
              disabled={isRunning || !isBackendConnected}
              className="bg-slate-950 border border-slate-800 text-slate-200 text-xs font-mono rounded px-1.5 py-0.5 focus:outline-hidden disabled:opacity-50"
            >
              <option value={0.2}>0.2s</option>
              <option value={0.5}>0.5s</option>
              <option value={1.0}>1.0s</option>
              <option value={2.0}>2.0s</option>
            </select>
          </div>
        </div>

        {/* Center: Play, Pause, Stop, Reset Controls */}
        <div className="flex items-center justify-center gap-2">
          {/* Play / Resume */}
          <button
            onClick={handlePlayOrResume}
            disabled={isActionPending || !isBackendConnected || (isRunning && !isPaused)}
            title={isRunning && isPaused ? 'Resume Replay' : 'Start Replay'}
            className={`flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold transition-all ${
              isRunning && !isPaused
                ? 'bg-slate-800 text-slate-500 cursor-not-allowed'
                : 'bg-blue-600 hover:bg-blue-500 text-white shadow-xs shadow-blue-600/30'
            } disabled:opacity-50`}
          >
            <Play className="w-4 h-4 fill-current" />
            <span>{isRunning && isPaused ? 'Resume' : 'Start Stream'}</span>
          </button>

          {/* Pause */}
          <button
            onClick={onPause}
            disabled={isActionPending || !isBackendConnected || !isRunning || isPaused}
            title="Pause Stream"
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-xs font-semibold transition-colors disabled:opacity-40 disabled:hover:bg-amber-600 disabled:cursor-not-allowed"
          >
            <Pause className="w-4 h-4 fill-current" />
            <span>Pause</span>
          </button>

          {/* Stop */}
          <button
            onClick={onStop}
            disabled={isActionPending || !isBackendConnected || !isRunning}
            title="Stop Stream"
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-rose-300 text-xs font-semibold transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            <span>Stop</span>
          </button>

          {/* Reset */}
          <button
            onClick={onReset}
            disabled={isActionPending || !isBackendConnected}
            title="Reset Stream"
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition-colors disabled:opacity-40"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
        </div>

        {/* Right: Window Progress & Actual Stream Status */}
        <div className="flex flex-wrap items-center justify-between lg:justify-end gap-3 text-xs">
          {currentTimestamp && (
            <div className="flex items-center gap-1.5 font-mono text-slate-400">
              <Clock className="w-3 h-3 text-slate-500" />
              <span>{currentTimestamp}</span>
            </div>
          )}

          {/* Stream Status Readout */}
          <div className="flex items-center gap-1.5 font-mono">
            <span className="text-slate-400">Status:</span>
            <span
              className={`font-semibold px-2 py-0.5 rounded text-[11px] ${
                isRunning && !isPaused
                  ? 'bg-emerald-500/10 text-emerald-300 border border-emerald-500/30'
                  : isPaused
                  ? 'bg-amber-500/10 text-amber-300 border border-amber-500/30'
                  : 'bg-slate-800 text-slate-400'
              }`}
            >
              {isRunning ? (isPaused ? 'PAUSED' : 'REPLAYING') : 'IDLE'}
            </span>
          </div>

          {/* Window / Stride Readout */}
          <div className="flex items-center gap-1.5 font-mono text-slate-300 bg-slate-950 px-2.5 py-1 rounded-lg border border-slate-800">
            <Layers className="w-3 h-3 text-slate-400" />
            <span>
              Window: <strong className="text-white">{currentWindow}</strong>
              {totalWindows > 0 && <span className="text-slate-400"> / {totalWindows}</span>}
            </span>
            {streamStatus?.window_size && (
              <span className="text-slate-400 text-[10px]">
                (size={streamStatus.window_size}, stride={streamStatus.stride})
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Progress & Notice Bar */}
      <div className="mt-3 pt-2.5 border-t border-slate-800/80 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs">
        {/* Scrubber visualization (backend authoritative notice) */}
        <div className="w-full sm:w-2/3 flex items-center gap-2 text-slate-400">
          <span className="font-mono text-[11px] text-slate-400 whitespace-nowrap">
            Completed: {completedWindows} windows
          </span>
          <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden relative">
            <div
              className="h-full bg-blue-500 transition-all duration-300"
              style={{
                width: `${
                  totalWindows > 0
                    ? Math.min(100, Math.max(0, (completedWindows / totalWindows) * 100))
                    : isRunning
                    ? 100
                    : 0
                }%`,
              }}
            />
          </div>
        </div>

        {/* Unobtrusive note about streaming pace vs seeking */}
        <div className="text-[10px] text-slate-400 flex items-center gap-1.5 italic">
          <Info className="w-3 h-3 text-slate-500 shrink-0" />
          <span>Replay pace set by interval ({delaySeconds}s). Backend streams complete windows sequentially.</span>
        </div>
      </div>
    </div>
  );
};
