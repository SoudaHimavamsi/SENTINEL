/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React from 'react';
import { X, Terminal, Info, Cpu, Database, UserCheck, Shield, Laptop, Globe, AlertTriangle } from 'lucide-react';

interface ConnectionGuideModalProps {
  isOpen: boolean;
  onClose: () => void;
  apiUrl: string;
}

export const ConnectionGuideModal: React.FC<ConnectionGuideModalProps> = ({ isOpen, onClose, apiUrl }) => {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-xs animate-in fade-in duration-200">
      <div className="relative w-full max-w-3xl max-h-[90vh] overflow-y-auto bg-slate-900 border border-slate-700 rounded-xl shadow-2xl p-6 text-slate-200">
        {/* Header */}
        <div className="flex items-start justify-between pb-4 border-b border-slate-800">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold px-2 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/20">
                FASTAPI INTEGRATION
              </span>
              <span className="text-xs text-slate-400">Local &amp; Remote Runtime Guide</span>
            </div>
            <h2 className="text-xl font-bold text-white mt-1">
              SENTINEL: Backend Connection &amp; Architecture
            </h2>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="space-y-6 mt-4 text-sm leading-relaxed">
          {/* Hosted Preview vs Local PC limitation notice */}
          <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-200">
            <div className="flex items-center gap-2 font-semibold text-amber-300 mb-1">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>Browser Security &amp; Localhost (127.0.0.1) Connectivity</span>
            </div>
            <p className="text-xs text-amber-200/90 leading-relaxed">
              When viewing this dashboard in a hosted HTTPS browser session, your browser may restrict direct connections to an unencrypted local service (<code className="text-amber-100 bg-black/30 px-1 py-0.5 rounded font-mono">http://127.0.0.1:8000</code>) due to Mixed Content policies.
              To connect seamlessly, either:
            </p>
            <ul className="text-xs list-disc list-inside mt-2 space-y-1 text-amber-100">
              <li>
                <strong>Option A (Recommended):</strong> Run the frontend locally on your PC alongside the backend with <code className="bg-black/30 px-1 py-0.5 rounded font-mono">npm run dev</code>.
              </li>
              <li>
                <strong>Option B:</strong> If previewing remotely, expose your local backend via an HTTPS tunnel (e.g., <code className="bg-black/30 px-1 py-0.5 rounded font-mono">ngrok http 8000</code>) and enter the HTTPS/WSS URL in the dashboard settings gear.
              </li>
            </ul>
          </div>

          {/* Running locally instructions */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="flex items-center gap-2 text-white font-semibold mb-2">
                <Laptop className="w-4 h-4 text-blue-400" />
                <span>1. Launch Python FastAPI Backend</span>
              </div>
              <p className="text-xs text-slate-400 mb-3">
                Run your FastAPI backend on port 8000 from your project repository:
              </p>
              <div className="p-3 rounded bg-black/60 border border-slate-800 font-mono text-xs text-emerald-400 space-y-1">
                <div className="text-slate-500"># Set Groq key for Tiebreaker</div>
                <div>export GROQ_API_KEY=&quot;gsk_...&quot;</div>
                <div className="text-slate-500 pt-1"># Start FastAPI app</div>
                <div>uvicorn main:app --port 8000 --reload</div>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="flex items-center gap-2 text-white font-semibold mb-2">
                <Globe className="w-4 h-4 text-purple-400" />
                <span>2. Launch Frontend Locally</span>
              </div>
              <p className="text-xs text-slate-400 mb-3">
                Start this React dashboard on port 3000 to connect directly:
              </p>
              <div className="p-3 rounded bg-black/60 border border-slate-800 font-mono text-xs text-purple-300 space-y-1">
                <div className="text-slate-500"># Start frontend dev server</div>
                <div>npm run dev</div>
                <div className="text-slate-500 pt-1"># Open in your browser</div>
                <div>http://localhost:3000</div>
              </div>
            </div>
          </div>

          {/* Backend Endpoints Map */}
          <div>
            <h3 className="text-xs font-bold text-white uppercase tracking-wider mb-2">
              Connected Backend Endpoints
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs font-mono">
              <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                <strong className="text-blue-400">GET /api/status</strong>
                <span className="block text-[11px] text-slate-400 mt-0.5 font-sans">
                  System status &amp; authoritative model thresholds (CNN ~0.205, IF 0.0)
                </span>
              </div>
              <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                <strong className="text-blue-400">GET /api/experiments</strong>
                <span className="block text-[11px] text-slate-400 mt-0.5 font-sans">
                  Available SKAB dataset CSV paths (e.g. valve1/1.csv)
                </span>
              </div>
              <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                <strong className="text-blue-400">POST /api/stream/start</strong>
                <span className="block text-[11px] text-slate-400 mt-0.5 font-sans">
                  Starts stream (supports 10-window test replay or full replay)
                </span>
              </div>
              <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                <strong className="text-blue-400">POST /api/stream/pause, resume, stop, reset</strong>
                <span className="block text-[11px] text-slate-400 mt-0.5 font-sans">
                  Interactive streaming lifecycle controls
                </span>
              </div>
              <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                <strong className="text-blue-400">WebSocket /ws/telemetry</strong>
                <span className="block text-[11px] text-slate-400 mt-0.5 font-sans">
                  Real-time 8-sensor telemetry and window inference events
                </span>
              </div>
              <div className="p-2.5 rounded bg-slate-950 border border-slate-800 text-slate-300">
                <strong className="text-blue-400">GET /api/reviews &amp; POST resolve</strong>
                <span className="block text-[11px] text-slate-400 mt-0.5 font-sans">
                  Pending disagreement cases and operator HITL actions
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="mt-6 pt-4 border-t border-slate-800 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-white text-xs font-medium rounded-lg transition-colors"
          >
            Close Guide
          </button>
        </div>
      </div>
    </div>
  );
};
