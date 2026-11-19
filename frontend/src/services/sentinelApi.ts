/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BackendEvaluationResponse,
  BackendReviewCase,
  BackendStatus,
  DetectorDecision,
  ResolveReviewPayload,
  StreamStartOptions,
  StreamStatusData,
  RulHistoryEvent,
  RulStatusResponse,
} from '../types/sentinel';

/**
 * Default API & WebSocket URLs
 * Configurable via environment variables VITE_SENTINEL_API_URL and VITE_SENTINEL_WS_URL,
 * or runtime override stored in localStorage.
 */
const DEFAULT_API_URL =
  (typeof import.meta !== 'undefined' && import.meta.env?.VITE_SENTINEL_API_URL) ||
  'http://192.168.0.100:8000';

function deriveWebSocketUrl(apiUrl: string): string {
  if (typeof import.meta !== 'undefined' && import.meta.env?.VITE_SENTINEL_WS_URL) {
    return import.meta.env.VITE_SENTINEL_WS_URL;
  }
  const clean = apiUrl.replace(/\/+$/, '');
  const wsProto = clean.startsWith('https') ? 'wss' : 'ws';
  const hostPart = clean.replace(/^https?:\/\//, '');
  return `${wsProto}://${hostPart}/ws/telemetry`;
}

export interface TelemetryMessage {
  type: 'telemetry' | 'stream_status' | 'error';
  data?: any;
  timestamp?: string;
  window_index?: number;
  case_id?: string | null;
  current_window?: number;
  sensors?: Record<string, number>;
  telemetry?: Record<string, number>;
  cnn?: {
    prediction: 0 | 1;
    prediction_label?: 'NORMAL' | 'ANOMALY';
    normal_probability?: number;
    anomaly_probability?: number;
    probability?: number;
    threshold?: number;
    score?: number;
    raw_score?: number;
  };
  isolation_forest?: {
    prediction: 0 | 1;
    prediction_label?: 'NORMAL' | 'ANOMALY';
    decision_score?: number;
    decision_function?: number;
    score_samples?: number;
    raw_prediction?: number;
    score?: number;
    threshold?: number;
    interpretation?: string;
  };
  if?: {
    prediction: 0 | 1;
    prediction_label?: 'NORMAL' | 'ANOMALY';
    decision_score?: number;
    decision_function?: number;
    score_samples?: number;
    raw_prediction?: number;
    score?: number;
    threshold?: number;
    interpretation?: string;
  };
  agreement?: {
    status: 'AGREE' | 'DISAGREE' | string;
    reason?: string;
    is_agreement?: boolean;
  };
  tiebreaker?: {
    recommendation: 'NORMAL' | 'ANOMALY' | 'UNCERTAIN' | string;
    rationale: string;
    confidence?: number;
    historical_cases?: any[];
  } | null;
  final_decision?: string;
  decision?: {
    case_id?: string | null;
    agreement_status?: string;
    next_stage?: string;
  } | string;
  ground_truth?: number | null;
}

export type TelemetryCallback = (msg: TelemetryMessage) => void;
export type StatusCallback = (status: StreamStatusData) => void;
export type ConnectionCallback = (connected: boolean, error?: string) => void;

class SentinelApiService {
  private apiUrl: string;
  private wsUrl: string;
  private socket: WebSocket | null = null;
  private reconnectTimeout: number | null = null;
  private isExplicitlyClosed = false;
  private telemetryListeners = new Set<TelemetryCallback>();
  private statusListeners = new Set<StatusCallback>();
  private connectionListeners = new Set<ConnectionCallback>();

  constructor() {
    const saved = typeof window !== 'undefined' ? localStorage.getItem('sentinel_api_url') : null;
    this.apiUrl = saved || DEFAULT_API_URL;
    this.wsUrl = deriveWebSocketUrl(this.apiUrl);
  }

  getApiUrl(): string {
    return this.apiUrl;
  }

  getWsUrl(): string {
    return this.wsUrl;
  }

  setApiUrl(newUrl: string): void {
    this.apiUrl = newUrl.replace(/\/+$/, '');
    this.wsUrl = deriveWebSocketUrl(this.apiUrl);
    if (typeof window !== 'undefined') {
      localStorage.setItem('sentinel_api_url', this.apiUrl);
    }
    // Reconnect socket with new URL
    this.disconnectWebSocket();
    this.connectWebSocket();
  }

  private async request<T>(
    path: string,
    options: RequestInit = {},
    timeoutMs = 6000,
  ): Promise<T> {
    const url = `${this.apiUrl}${path.startsWith('/') ? path : `/${path}`}`;
    const headers = {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      ...(options.headers || {}),
    };

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await fetch(url, {
        ...options,
        headers,
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        let errMessage = `HTTP error ${response.status}: ${response.statusText}`;
        try {
          const body = await response.json();
          if (body?.detail) errMessage = String(body.detail);
          else if (body?.error) errMessage = String(body.error);
          else if (body?.message) errMessage = String(body.message);
        } catch {
          // ignore json parse error
        }
        throw new Error(errMessage);
      }

      return await response.json();
    } catch (err: any) {
      clearTimeout(timeoutId);
      if (err.name === 'AbortError') {
        throw new Error(`Request timed out connecting to backend at ${url}`);
      }
      throw err;
    }
  }

  /**
   * GET /api/status
   * Authoritative backend status, thresholds, and current stream state.
   */
  async getStatus(): Promise<BackendStatus> {
    try {
      const data = await this.request<any>('/api/status');

      const cnnThresh =
        data?.thresholds?.cnn ??
        data?.models?.cnn?.threshold ??
        0.205; // authoritative checkpoint threshold

      const ifThresh =
        data?.thresholds?.isolation_forest ??
        data?.models?.isolation_forest?.threshold ??
        0.0; // authoritative IF threshold

      return {
        isConnected: true,
        endpoint: this.apiUrl,
        wsEndpoint: this.wsUrl,
        lastChecked: new Date().toLocaleTimeString(),
        details: 'Connected to FastAPI SENTINEL backend.',
        status: data?.status || 'ready',
        stream: data?.stream,
        thresholds: {
          cnn: cnnThresh,
          isolation_forest: ifThresh,
        },
        models: data?.models,
      };
    } catch (err: any) {
      return {
        isConnected: false,
        endpoint: this.apiUrl,
        wsEndpoint: this.wsUrl,
        lastChecked: new Date().toLocaleTimeString(),
        details: err?.message || 'Cannot reach backend at ' + this.apiUrl,
      };
    }
  }

  /**
   * GET /api/experiments
   * List of available SKAB dataset CSV paths.
   */
  async getExperiments(): Promise<string[]> {
    const data = await this.request<any>('/api/experiments');
    if (Array.isArray(data)) {
      return data.map((item) => (typeof item === 'string' ? item : item.path || item.id || item.name));
    }
    if (data?.experiments && Array.isArray(data.experiments)) {
      return data.experiments.map((item: any) =>
        typeof item === 'string' ? item : item.path || item.id || item.name
      );
    }
    return [];
  }

  /**
   * POST /api/stream/start
   */
  async startStream(options: StreamStartOptions): Promise<any> {
    return this.request('/api/stream/start', {
      method: 'POST',
      body: JSON.stringify({
        experiment: options.experiment,
        realtime: options.realtime ?? false,
        delay_seconds: options.delay_seconds ?? 0.5,
        max_windows: options.max_windows ?? undefined,
      }),
    });
  }

  /**
   * POST /api/stream/pause
   */
  async pauseStream(): Promise<any> {
    return this.request('/api/stream/pause', { method: 'POST' });
  }

  /**
   * POST /api/stream/resume
   */
  async resumeStream(): Promise<any> {
    return this.request('/api/stream/resume', { method: 'POST' });
  }

  /**
   * POST /api/stream/stop
   */
  async stopStream(): Promise<any> {
    return this.request('/api/stream/stop', { method: 'POST' });
  }

  /**
   * POST /api/stream/reset
   */
  async resetStream(): Promise<any> {
    return this.request('/api/stream/reset', { method: 'POST' });
  }

  /**
   * GET /api/telemetry/latest
   */
  async getLatestTelemetry(): Promise<any> {
    return this.request('/api/telemetry/latest');
  }

  async getRulStatus(): Promise<RulStatusResponse> {
    return this.request<RulStatusResponse>('/api/rul/status');
  }

  async getRulHistory(engineId?: number, limit = 50): Promise<RulHistoryEvent[]> {
    const query = new URLSearchParams({ limit: String(limit) });
    if (engineId !== undefined) query.set('engine_id', String(engineId));
    const data = await this.request<any>(`/api/rul/history?${query.toString()}`);
    return Array.isArray(data) ? data : [];
  }

  async getFd004Replay(engineId?: number): Promise<{
    dataset: string;
    filename: string;
    feature_names: string[];
    window_size: number;
    engine_ids: number[];
    engine_id: number | null;
    observations: Array<{
      asset_id: string;
      timestamp: string;
      source_dataset: string;
      sensor_values: Record<string, number>;
      sequence_id: string;
    }>;
  }> {
    const query = engineId === undefined ? '' : `?engine_id=${engineId}`;
    return this.request(`/api/rul/replay/fd004${query}`, {}, 30000);
  }

  async runRulReplay(payload: {
    engine_id: number;
    observations: Array<{
      asset_id: string;
      timestamp: string;
      source_dataset: string;
      sensor_values: Record<string, number>;
      sequence_id: string;
    }>;
    horizon?: number;
    mc_samples?: number;
  }): Promise<any> {
    return this.request('/api/rul/replay', {
      method: 'POST',
      body: JSON.stringify(payload),
    }, 30000);
  }

  async resetRulSimulation(engineId: number): Promise<void> {
    await this.request(`/api/rul/simulation/reset?engine_id=${engineId}`, {
      method: 'POST',
    });
  }

  async stepRulSimulation(payload: {
    engine_id: number;
    observation: {
      asset_id: string;
      timestamp: string;
      source_dataset: string;
      sensor_values: Record<string, number>;
      sequence_id: string;
    };
    horizon?: number;
    mc_samples?: number;
  }): Promise<any> {
    return this.request('/api/rul/simulation/step', {
      method: 'POST',
      body: JSON.stringify(payload),
    }, 15000);
  }

  async askTiebreaker(caseId: string): Promise<any> {
    return this.request(`/api/hitl/${encodeURIComponent(caseId)}/ask-tiebreaker`, {
      method: 'POST',
    });
  }

  /**
   * GET /api/reviews
   * Returns pending human review cases.
   */
  async getReviews(): Promise<BackendReviewCase[]> {
    const data = await this.request<any>('/api/reviews');

    const reviews = Array.isArray(data)
      ? data
      : Array.isArray(data?.reviews)
        ? data.reviews
        : Array.isArray(data?.cases)
          ? data.cases
          : [];

    return reviews.map((item: any) => {
      const caseId = String(item.case_id || item.id || '');
      const parts = caseId.match(/^(.*):(\d+)$/);

      const toDecision = (value: any): DetectorDecision =>
        String(value).toUpperCase() === 'ANOMALY' || value === 1
          ? 1
          : 0;

      const hasTiebreaker =
        item.recommendation || item.rationale || item.uncertainty;

      return {
        ...item,

        id: caseId,
        case_id: caseId,

        experiment: item.experiment || parts?.[1] || '',
        window_index: item.window_index ?? (parts ? Number(parts[2]) : 0),

        timestamp: item.timestamp || '',

        cnn_prediction: toDecision(item.cnn_prediction),
        cnn_score: item.cnn_score,
        cnn_anomaly_probability: item.cnn_score,

        if_prediction: toDecision(item.isolation_forest_prediction),
        if_decision_score: item.isolation_forest_score,
        if_score: item.isolation_forest_score,

        tiebreaker: hasTiebreaker
          ? {
              recommendation: item.recommendation || 'UNCERTAIN',
              rationale: item.rationale || '',
              uncertainty: item.uncertainty,
              historical_cases: item.historical_cases || [],
              provider: 'Groq',
            }
          : null,

        tiebreaker_status: item.tiebreaker_status || (hasTiebreaker ? 'READY' : 'NOT_REQUESTED'),
        tiebreaker_error: item.tiebreaker_error || null,
        historical_cases: item.historical_cases || [],

        status: item.status || 'AWAITING_REVIEW',
      };
    });
  }

  /**
   * POST /api/reviews/{case_id}/resolve
   */
  async resolveReview(caseId: string, payload: ResolveReviewPayload): Promise<any> {
    return this.request(`/api/reviews/${encodeURIComponent(caseId)}/resolve`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * GET /api/evaluation
   * Returns saved evaluation CSV metadata, row counts, and thresholds.
   */
  async getEvaluation(): Promise<BackendEvaluationResponse> {
    return this.request<BackendEvaluationResponse>('/api/evaluation');
  }

  /**
   * WebSocket Connection Manager for /ws/telemetry
   */
  connectWebSocket(): void {
    if (typeof window === 'undefined') return;

    if (this.socket && (this.socket.readyState === WebSocket.OPEN || this.socket.readyState === WebSocket.CONNECTING)) {
      return;
    }

    this.isExplicitlyClosed = false;

    try {
      this.socket = new WebSocket(this.wsUrl);

      this.socket.onopen = () => {
        this.notifyConnection(true);
      };

      this.socket.onmessage = (event) => {
        try {
          const raw = JSON.parse(event.data);
          this.handleSocketMessage(raw);
        } catch (err) {
          console.warn('[SENTINEL WS] Non-JSON payload received:', event.data);
        }
      };

      this.socket.onerror = (event) => {
        console.warn('[SENTINEL WS] WebSocket error:', event);
        this.notifyConnection(false, 'WebSocket connection error');
      };

      this.socket.onclose = () => {
        this.notifyConnection(false);
        this.socket = null;

        // Attempt a quiet reconnection after 3 seconds if not explicitly closed
        if (!this.isExplicitlyClosed) {
          if (this.reconnectTimeout) clearTimeout(this.reconnectTimeout);
          this.reconnectTimeout = window.setTimeout(() => {
            this.connectWebSocket();
          }, 3000);
        }
      };
    } catch (err: any) {
      this.notifyConnection(false, err?.message || 'Failed to create WebSocket');
    }
  }

  disconnectWebSocket(): void {
    this.isExplicitlyClosed = true;
    if (this.reconnectTimeout) {
      clearTimeout(this.reconnectTimeout);
      this.reconnectTimeout = null;
    }
    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }
    this.notifyConnection(false);
  }

  private handleSocketMessage(msg: any): void {
    // If msg has type 'stream_status', notify status listeners
    if (msg.type === 'stream_status' || (msg.is_running !== undefined && msg.current_window !== undefined)) {
      const status: StreamStatusData = {
        is_running: Boolean(msg.is_running),
        is_paused: Boolean(msg.is_paused),
        current_window: Number(msg.current_window ?? msg.window ?? 0),
        total_windows: Number(msg.total_windows ?? 0),
        completed_windows: Number(msg.completed_windows ?? msg.current_window ?? 0),
        experiment: String(msg.experiment || ''),
        window_size: msg.window_size,
        stride: msg.stride,
        error: msg.error || null,
      };
      for (const listener of this.statusListeners) {
        listener(status);
      }
    }

    // If message is telemetry
    if (msg.type === 'telemetry' || msg.sensors || msg.cnn || msg.cnn_prediction !== undefined) {
      for (const listener of this.telemetryListeners) {
        listener(msg);
      }
    }
  }

  onTelemetry(callback: TelemetryCallback): () => void {
    this.telemetryListeners.add(callback);
    return () => this.telemetryListeners.delete(callback);
  }

  onStreamStatus(callback: StatusCallback): () => void {
    this.statusListeners.add(callback);
    return () => this.statusListeners.delete(callback);
  }

  onConnectionChange(callback: ConnectionCallback): () => void {
    this.connectionListeners.add(callback);
    return () => this.connectionListeners.delete(callback);
  }

  private notifyConnection(connected: boolean, error?: string): void {
    for (const listener of this.connectionListeners) {
      listener(connected, error);
    }
  }
}

export const sentinelApi = new SentinelApiService();
