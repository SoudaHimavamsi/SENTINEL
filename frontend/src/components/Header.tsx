/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import { HelpCircle, RefreshCw, Radio, Settings, Check } from 'lucide-react';

export type DashboardSection =
  | 'overview'
  | 'anomaly'
  | 'rul'
  | 'review'
  | 'evaluation';

interface HeaderProps {
  activeSection: DashboardSection;
  onSelectSection: (section: DashboardSection) => void;
  pendingReviewCount: number;
  onOpenGuide: () => void;
  isBackendConnected: boolean;
  isWsConnected: boolean;
  apiUrl: string;
  onSaveApiUrl: (newUrl: string) => void;
  onCheckBackend: () => void;
  isCheckingBackend: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  activeSection,
  onSelectSection,
  pendingReviewCount,
  onOpenGuide,
  isBackendConnected,
  isWsConnected,
  apiUrl,
  onSaveApiUrl,
  onCheckBackend,
  isCheckingBackend,
}) => {
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [customUrl, setCustomUrl] = useState(apiUrl);
  const [urlSaved, setUrlSaved] = useState(false);

  const handleSaveUrl = (e: React.FormEvent) => {
    e.preventDefault();
    onSaveApiUrl(customUrl.trim());
    setUrlSaved(true);
    setTimeout(() => setUrlSaved(false), 2000);
  };

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-800 bg-slate-950/90 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
        {/* Zone 1: Brand Wordmark */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => onSelectSection('overview')}
            className="flex items-center gap-2.5 text-left group focus:outline-hidden"
          >
            <div className="w-8 h-8 rounded bg-gradient-to-br from-blue-600 to-indigo-700 flex items-center justify-center font-bold text-white text-base tracking-wider shadow-sm shadow-blue-500/20">
              S
            </div>
            <div>
              <div className="text-base font-bold tracking-tight text-white group-hover:text-blue-400 transition-colors whitespace-nowrap">
                SENTINEL
              </div>
              <div className="text-[10px] text-slate-400 font-medium tracking-wide uppercase">
                Predictive Maintenance
              </div>
            </div>
          </button>
        </div>

        {/* Zone 2: Navigation Links */}
        <nav className="flex items-center gap-1 sm:gap-2">
          <button
            onClick={() => onSelectSection('overview')}
            className={`px-3 py-1.5 text-xs sm:text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
              activeSection === 'overview'
                ? 'bg-slate-800 text-white font-semibold shadow-xs'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
            }`}
          >
            Overview
          </button>

          <button
            onClick={() => onSelectSection('anomaly')}
            className={`px-3 py-1.5 text-xs sm:text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
              activeSection === 'anomaly'
                ? 'bg-slate-800 text-white font-semibold shadow-xs'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
            }`}
          >
            Anomaly Detection
          </button>

          <button
            onClick={() => onSelectSection('rul')}
            className={`px-3 py-1.5 text-xs sm:text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
              activeSection === 'rul'
                ? 'bg-slate-800 text-white font-semibold shadow-xs'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
            }`}
          >
            RUL
          </button>

          <button
            onClick={() => onSelectSection('review')}
            className={`flex items-center gap-1.5 px-3 py-1.5 text-xs sm:text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
              activeSection === 'review'
                ? 'bg-slate-800 text-white font-semibold shadow-xs'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
            }`}
          >
            <span>Human Review</span>
            {pendingReviewCount > 0 && (
              <span className="inline-flex items-center justify-center px-1.5 py-0.2 text-[10px] font-semibold rounded bg-amber-500/20 text-amber-300 border border-amber-500/30 font-mono">
                {pendingReviewCount}
              </span>
            )}
          </button>

          <button
            onClick={() => onSelectSection('evaluation')}
            className={`px-3 py-1.5 text-xs sm:text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
              activeSection === 'evaluation'
                ? 'bg-slate-800 text-white font-semibold shadow-xs'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/60'
            }`}
          >
            Model Evaluation
          </button>
        </nav>

        {/* Zone 3: Primary Action & Status */}
        <div className="flex items-center gap-2 sm:gap-3 shrink-0 relative">
          {/* Connection Status Badge */}
          <div className="flex items-center gap-1.5 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium border ${
                isBackendConnected
                  ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                  : 'bg-rose-500/10 text-rose-300 border-rose-500/30'
              }`}
            >
              <Radio
                className={`w-3 h-3 ${
                  isBackendConnected ? 'text-emerald-400 animate-pulse' : 'text-rose-400'
                }`}
              />
              <span className="hidden sm:inline">
                {isBackendConnected
                  ? isWsConnected
                    ? 'Backend & WS Live'
                    : 'Backend Online (WS Reconnecting)'
                  : 'Backend Disconnected'}
              </span>
              <span className="sm:hidden">
                {isBackendConnected ? 'Online' : 'Offline'}
              </span>
            </span>

            {/* Check/Refresh Button */}
            <button
              onClick={onCheckBackend}
              disabled={isCheckingBackend}
              title="Ping backend"
              className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition-colors disabled:opacity-50"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${isCheckingBackend ? 'animate-spin text-blue-400' : ''}`}
              />
            </button>

            {/* Config URL Popover Toggle */}
            <button
              onClick={() => setIsSettingsOpen(!isSettingsOpen)}
              title="Configure API & WebSocket endpoint"
              className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            >
              <Settings className="w-3.5 h-3.5" />
            </button>
          </div>

          <button
            onClick={onOpenGuide}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-lg transition-colors whitespace-nowrap"
          >
            <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
            <span className="hidden md:inline">Connection Guide</span>
            <span className="md:hidden">Guide</span>
          </button>

          {/* Endpoint Settings Dropdown */}
          {isSettingsOpen && (
            <div className="absolute right-0 top-12 w-80 bg-slate-900 border border-slate-700 rounded-xl shadow-2xl p-4 text-xs text-slate-200 z-50 animate-in fade-in duration-150">
              <div className="flex items-center justify-between pb-2 border-b border-slate-800 mb-3">
                <span className="font-semibold text-white">Backend Connection</span>
                <button
                  onClick={() => setIsSettingsOpen(false)}
                  className="text-slate-400 hover:text-white"
                >
                  ✕
                </button>
              </div>

              <form onSubmit={handleSaveUrl} className="space-y-3">
                <div>
                  <label className="text-[11px] text-slate-400 block mb-1">
                    FastAPI Endpoint (VITE_SENTINEL_API_URL):
                  </label>
                  <input
                    type="text"
                    value={customUrl}
                    onChange={(e) => setCustomUrl(e.target.value)}
                    placeholder="http://127.0.0.1:8000"
                    className="w-full bg-slate-950 border border-slate-700 rounded-md px-2.5 py-1.5 text-xs font-mono text-white focus:outline-hidden focus:border-blue-500"
                  />
                  <span className="text-[10px] text-slate-400 block mt-1">
                    WebSocket auto-derives to <code className="text-slate-300 font-mono">/ws/telemetry</code>
                  </span>
                </div>

                <div className="flex items-center justify-between pt-1">
                  <button
                    type="button"
                    onClick={() => {
                      setCustomUrl('http://127.0.0.1:8000');
                      onSaveApiUrl('http://127.0.0.1:8000');
                    }}
                    className="text-[11px] text-blue-400 hover:underline"
                  >
                    Reset to 127.0.0.1:8000
                  </button>

                  <button
                    type="submit"
                    className="flex items-center gap-1 px-3 py-1 bg-blue-600 hover:bg-blue-500 text-white font-medium rounded-md transition-colors"
                  >
                    {urlSaved ? <Check className="w-3 h-3" /> : null}
                    <span>{urlSaved ? 'Saved' : 'Save & Reconnect'}</span>
                  </button>
                </div>
              </form>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
