export type Reliability = 'insufficient' | 'low' | 'medium' | 'high';

export type RmssdCategory = 'calm' | 'normal' | 'moderate' | 'high';
export type BaevskyCategory = 'very_calm' | 'normal' | 'moderate' | 'high' | 'very_high';
export type LfhfCategory = 'parasympathetic' | 'balanced' | 'sympathetic' | 'highly_stressed';

export interface RmssdSnapshot {
  value: number | null;
  score: number | null;
  category: RmssdCategory | null;
  reliability: Reliability;
}
export interface BaevskySnapshot {
  value: number | null;
  category: BaevskyCategory | null;
  reliability: Reliability;
}
export interface LfhfSnapshot {
  value: number | null;
  category: LfhfCategory | null;
  reliability: Reliability;
}
export interface SnsPnsSnapshot {
  sns: number | null;
  pns: number | null;
  reliability: Reliability;
}
export interface MetricsPayload {
  rmssd: RmssdSnapshot;
  baevsky: BaevskySnapshot;
  lfhf: LfhfSnapshot;
  snsPns: SnsPnsSnapshot;
}

export type ClientMessage =
  | { type: 'start'; mode: 'realtime' | 'video'; fps: number }
  | { type: 'stop' };

export type ServerMessage =
  | { type: 'ready'; fps: number; duration: number }
  | {
      type: 'tick';
      t: number;
      progress: number;
      faceDetected: boolean;
      sqi: number;
      hr: number | null;
      bvpDelta: number[];
      metrics: MetricsPayload;
    }
  | {
      type: 'final';
      duration: number;
      hr: number | null;
      bvpFull: number[];
      rrIntervals: number[];
      sqiMean: number;
      metrics: MetricsPayload;
    }
  | { type: 'warn'; code: 'FACE_LOST' | 'LOW_SQI' | 'BAD_MESSAGE' | 'ALREADY_STARTED' | 'LOW_FPS'; message: string }
  | { type: 'error'; code: 'INFER_FAILED' | 'INTERNAL'; message: string };
