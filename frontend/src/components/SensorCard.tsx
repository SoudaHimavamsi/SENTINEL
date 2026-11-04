/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React from 'react';
import { SensorMeta } from '../types/sentinel';

interface SensorCardProps {
  meta: SensorMeta;
  currentValue: number | null | undefined;
  history: number[];
  isAnomaly: boolean;
}

export const SensorCard: React.FC<SensorCardProps> = ({
  meta,
  currentValue,
  history,
  isAnomaly,
}) => {
  const hasValue = currentValue !== null && currentValue !== undefined && !isNaN(currentValue);

  // Status computation based on configured reference thresholds
  let status: 'normal' | 'warning' | 'anomaly' | 'idle' = 'idle';

  if (hasValue) {
    const isWarning = currentValue < meta.normalMin || currentValue > meta.normalMax;
    const isCritical = currentValue < meta.warningLow || currentValue > meta.warningHigh;

    if (isAnomaly || isCritical) {
      status = 'anomaly';
    } else if (isWarning) {
      status = 'warning';
    } else {
      status = 'normal';
    }
  }

  const statusConfig = {
    idle: {
      color: 'text-slate-500',
      badgeBg: 'bg-slate-800 text-slate-400 border-slate-700',
      badgeText: 'WAITING',
      stroke: '#475569',
      fill: 'rgba(71, 85, 105, 0.05)',
    },
    normal: {
      color: 'text-emerald-400',
      badgeBg: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
      badgeText: 'NOMINAL',
      stroke: '#10b981',
      fill: 'rgba(16, 185, 129, 0.08)',
    },
    warning: {
      color: 'text-amber-400',
      badgeBg: 'bg-amber-500/10 text-amber-400 border-amber-500/20',
      badgeText: 'WARNING',
      stroke: '#f59e0b',
      fill: 'rgba(245, 158, 11, 0.08)',
    },
    anomaly: {
      color: 'text-rose-400',
      badgeBg: 'bg-rose-500/10 text-rose-400 border-rose-500/20',
      badgeText: 'ANOMALY',
      stroke: '#f43f5e',
      fill: 'rgba(244, 63, 94, 0.12)',
    },
  }[status];

  // SVG Sparkline Math derived ONLY from actual received sample history
  const width = 240;
  const height = 48;
  const paddingY = 4;

  let polylineStr = '';
  let areaPoints = '';
  let lastPointX = '0';
  let lastPointY = '0';

  if (history.length >= 2) {
    const minVal = Math.min(...history);
    const maxVal = Math.max(...history);
    const range = maxVal - minVal || 0.001;

    const points = history.map((val, idx) => {
      const x = (idx / (history.length - 1)) * width;
      const normalizedY = (val - minVal) / range;
      const y = height - paddingY - normalizedY * (height - paddingY * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    polylineStr = points.join(' ');
    areaPoints = `0,${height} ${polylineStr} ${width},${height}`;
    const last = points[points.length - 1].split(',');
    lastPointX = last[0];
    lastPointY = last[1];
  }

  // Delta calculation from real history
  let deltaStr = '';
  if (hasValue && history.length > 1) {
    const prev = history[history.length - 2];
    const diff = currentValue - prev;
    deltaStr = `${diff >= 0 ? '+' : ''}${diff.toFixed(meta.precision)}`;
  }

  return (
    <div className="bg-slate-900/90 border border-slate-800 hover:border-slate-700/80 rounded-xl p-4 transition-all shadow-xs flex flex-col justify-between min-h-[175px]">
      {/* Top: Label and Status Badge */}
      <div className="flex items-start justify-between gap-2">
        <div>
          <span className="text-xs font-semibold text-slate-200 tracking-tight block">
            {meta.label}
          </span>
          <span className="text-[10px] text-slate-400 block mt-0.5 line-clamp-1">
            {meta.description}
          </span>
        </div>
        <span
          className={`text-[10px] font-mono font-medium px-2 py-0.5 rounded border whitespace-nowrap shrink-0 ${statusConfig.badgeBg}`}
        >
          {statusConfig.badgeText}
        </span>
      </div>

      {/* Middle: Big Metric Value & Units */}
      <div className="my-2.5 flex items-baseline justify-between">
        <div className="flex items-baseline gap-1.5">
          {hasValue ? (
            <>
              <span className={`text-2xl font-bold font-mono tracking-tight tabular-nums ${statusConfig.color}`}>
                {currentValue.toFixed(meta.precision)}
              </span>
              <span className="text-xs text-slate-400 font-medium">{meta.unit}</span>
            </>
          ) : (
            <span className="text-sm font-mono text-slate-400 italic">
              Awaiting telemetry...
            </span>
          )}
        </div>

        {/* Delta */}
        {deltaStr && (
          <div className="text-[11px] font-mono text-slate-400 tabular-nums">
            {deltaStr}
          </div>
        )}
      </div>

      {/* Bottom: Sparkline & Configured Envelopes */}
      <div className="pt-2 border-t border-slate-800/80">
        <div className="h-10 w-full overflow-hidden flex items-center justify-center">
          {history.length >= 2 ? (
            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="w-full h-full overflow-visible"
              preserveAspectRatio="none"
            >
              <polygon points={areaPoints} fill={statusConfig.fill} />
              <polyline
                points={polylineStr}
                fill="none"
                stroke={statusConfig.stroke}
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle
                cx={lastPointX}
                cy={lastPointY}
                r="3"
                fill={statusConfig.stroke}
              />
            </svg>
          ) : (
            <div className="text-[10px] text-slate-400 italic text-center">
              {history.length === 1 ? '1 sample recorded' : 'No stream samples received'}
            </div>
          )}
        </div>

        {/* Explicitly labeled reference limits */}
        <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mt-1">
          <span>Ref Min: {meta.normalMin}</span>
          <span className="text-slate-400 font-sans text-[9px] uppercase tracking-wider">
            ({history.length} pts)
          </span>
          <span>Ref Max: {meta.normalMax}</span>
        </div>
      </div>
    </div>
  );
};
