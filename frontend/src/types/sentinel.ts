/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export type SensorId =
  | 'Accelerometer1RMS'
  | 'Accelerometer2RMS'
  | 'Current'
  | 'Pressure'
  | 'Temperature'
  | 'Thermocouple'
  | 'Voltage'
  | 'Volume Flow RateRMS';

export interface SensorMeta {
  id: SensorId;
  label: string;
  unit: string;
  normalMin: number;
  normalMax: number;
  warningLow: number;
  warningHigh: number;
  description: string;
  precision: number;
}

export interface TelemetrySample {
  timestamp: string;
  sampleIndex: number;
  values: Record<SensorId, number | null>;
  groundTruthAnomaly?: number | null;
}

export type AgreementStatus = 'AGREE' | 'DISAGREE' | 'UNAVAILABLE';
export type DetectorDecision = 0 | 1;

export interface HistoricalFaultCase {
  id?: string;
  case_id?: string;
  experiment?: string;
  similarity?: number;
  distance?: number;
  evidence_quality?: string;
  exact_match?: boolean;
  fault_type?: string;
  diagnosis?: string;
  confirmed_diagnosis?: string;
  rationale?: string;
  document?: string;

  metadata?: {
    resolved_diagnosis?: string;
    ai_recommendation?: string;
    [key: string]: unknown;
  };
}

export interface TiebreakerResult {
  recommendation: 'NORMAL' | 'ANOMALY' | 'UNCERTAIN' | string;
  confidence?: number;
  rationale: string;
  provider?: string;
  model?: string;
  historical_cases?: HistoricalFaultCase[];
  evidence_references?: string[];
  uncertainty?: string;
}

export interface CNNInferenceData {
  prediction: DetectorDecision;
  prediction_label: 'NORMAL' | 'ANOMALY';
  anomaly_probability?: number;
  normal_probability?: number;
  probability: number;
  threshold: number;
  score?: number;
  raw_score?: number;
}

export interface IsolationForestInferenceData {
  prediction: DetectorDecision;
  prediction_label: 'NORMAL' | 'ANOMALY';
  decision_score: number;
  decision_function?: number;
  score_samples?: number;
  raw_prediction?: number;
  threshold: number;
  interpretation?: string;
}

export interface AgreementData {
  status: AgreementStatus;
  reason?: string;
  is_agreement?: boolean;
}

export interface WindowInference {
  windowIndex: number;
  timestamp: string;
  experiment: string;
  caseId?: string | null;
  cnn: CNNInferenceData;
  isolationForest: IsolationForestInferenceData;
  agreement: AgreementData;
  tiebreaker?: TiebreakerResult | null;
  finalDecision: 'NORMAL' | 'ANOMALY' | 'PENDING_REVIEW' | 'ESCALATED' | 'UNCERTAIN' | string;
  groundTruth?: number | null;
}

export type HITLAction = 'APPROVE' | 'OVERRIDE' | 'ESCALATE';
export type HITLDiagnosis = 'NORMAL' | 'ANOMALY' | 'UNCERTAIN';

export interface ResolveReviewPayload {
  action: HITLAction;
  override_diagnosis?: HITLDiagnosis;
  resolution?: string;
}
export interface BackendReviewCase {
  id: string;
  case_id?: string;
  window_index: number;
  timestamp: string;
  experiment: string;

  cnn_prediction: DetectorDecision;
  cnn_score?: number;
  cnn_anomaly_probability?: number;
  cnn_probability?: number;

  isolation_forest_prediction?: DetectorDecision;
  isolation_forest_score?: number;

  if_prediction?: DetectorDecision;
  if_decision_score?: number;
  if_score?: number;

  sensors?: Partial<Record<SensorId, number>>;
  sensor_snapshot?: Partial<Record<SensorId, number>>;

  tiebreaker?: TiebreakerResult | null;
  tiebreaker_status?: 'NOT_REQUESTED' | 'PROCESSING' | 'READY' | 'FAILED' | string;
  tiebreaker_error?: string | null;
  historical_cases?: HistoricalFaultCase[];

  status: 'PENDING' | 'AWAITING_REVIEW' | 'RESOLVED' | 'APPROVED' | 'OVERRIDDEN' | 'ESCALATED';

  resolved_action?: HITLAction;
  resolved_diagnosis?: HITLDiagnosis;
  resolution?: string;
  resolved_at?: string;
  requires_follow_up?: boolean;
}

export interface StreamStatusData {
  is_running: boolean;
  is_paused: boolean;
  current_window: number;
  total_windows: number;
  completed_windows: number;
  experiment: string;
  window_size?: number;
  stride?: number;
  error?: string | null;
}

export interface StreamStartOptions {
  experiment: string;
  realtime?: boolean;
  delay_seconds: number;
  max_windows?: number | null;
}

export interface BackendStatus {
  isConnected: boolean;
  endpoint: string;
  wsEndpoint: string;
  lastChecked: string;
  details: string;
  status?: string;
  stream?: StreamStatusData;
  thresholds?: {
    cnn: number;
    isolation_forest: number;
  };
  models?: {
    cnn?: { loaded: boolean; threshold?: number; status?: string };
    isolation_forest?: {
      loaded: boolean;
      threshold?: number;
      status?: string;
      feature_count?: number;
      score_method?: string;
    };
  };
}

export interface RulStatusResponse {
  status: 'ready' | 'not_configured' | 'unavailable' | string;
  available: boolean;
  reason?: string;
  prediction_status?: 'available' | 'compatible_window_unavailable' | 'inference_unavailable' | string;
  history?: {
    count?: number;
    latest_timestamp?: string | null;
  };
  metadata?: {
    feature_names?: string[];
    window_size?: number;
    model_type?: string;
    model_version?: string;
    rul_cap?: number;
    dataset?: string;
    [key: string]: unknown;
  };
  artifacts?: {
    paths?: Record<string, string | null>;
    missing?: Record<string, string>;
  };
}

export interface RulHistoryEvent {
  event_id?: number;
  engine_id: number;
  timestamp: string;
  kind: 'prediction' | 'forecast' | string;
  payload: {
    predicted_rul?: number;
    predictions?: number[];
    offsets?: number[];
    uncertainty?: {
      lower?: number[];
      upper?: number[];
      confidence?: number;
    };
    [key: string]: unknown;
  };
}

export interface BackendEvaluationResponse {
  files?: Array<{
    name: string;
    path: string;
    rows?: number;
    columns?: string[];
  }>;
  thresholds?: {
    cnn?: number;
    isolation_forest?: number;
    stride?: number;
    window_size?: number;
  };
  details?: string;
}

export interface VerifiedBenchmarkMetric {
  experiment: string;
  name: string;
  windowsCount: number;
  normalWindows: number;
  anomalyWindows: number;
  cnn: {
    accuracy?: number;
    precision: number;
    recall: number;
    f1Score: number;
    rocAuc: number;
    threshold: number;
  };
  isolationForest: {
    accuracy?: number;
    precision: number;
    recall: number;
    f1Score: number;
    rocAuc: number;
    threshold: number;
  };
  fusion: {
    accuracy?: number;
    precision: number;
    recall: number;
    f1Score: number;
    rocAuc: number;
    threshold: number;
  };
}
