import { create } from 'zustand';
import type { MetricsPayload, ServerMessage } from '@/shared/api/ws-protocol';
import type { Mode, Status } from '@/entities/measurement';
import { APP_CONFIG } from '@/shared/config/app-config';

interface SessionState {
  status: Status;
  mode: Mode | null;
  startedAt: number | null;
  progress: number;
  bvpSamples: number[];
  hr: number | null;
  sqi: number;
  faceDetected: boolean;
  metrics: MetricsPayload | null;
  finalBvp: number[] | null;
  warn: { code: string; message: string } | null;

  reset(): void;
  start(mode: Mode): void;
  setStatus(s: Status): void;
  applyServer(msg: ServerMessage): void;
}

const empty: Omit<SessionState, 'reset' | 'start' | 'setStatus' | 'applyServer'> = {
  status: 'idle',
  mode: null,
  startedAt: null,
  progress: 0,
  bvpSamples: [],
  hr: null,
  sqi: 0,
  faceDetected: false,
  metrics: null,
  finalBvp: null,
  warn: null,
};

const MAX_BVP = APP_CONFIG.durationSec * APP_CONFIG.targetFps;

export const useSessionStore = create<SessionState>((set, get) => ({
  ...empty,
  reset: () => set({ ...empty }),
  start: (mode) => set({ ...empty, mode, status: 'preparing' }),
  setStatus: (s) => set({ status: s }),
  applyServer: (msg) => {
    if (msg.type === 'ready') {
      set({ status: 'measuring', startedAt: performance.now() });
    } else if (msg.type === 'tick') {
      const prev = get().bvpSamples;
      const merged = prev.concat(msg.bvpDelta).slice(-MAX_BVP);
      set({
        progress: msg.progress,
        bvpSamples: merged,
        hr: msg.hr,
        sqi: msg.sqi,
        faceDetected: msg.faceDetected,
        metrics: msg.metrics,
      });
    } else if (msg.type === 'final') {
      set({
        status: 'done',
        progress: 1,
        finalBvp: msg.bvpFull,
        hr: msg.hr,
        sqi: msg.sqiMean,
        metrics: msg.metrics,
      });
    } else if (msg.type === 'warn') {
      set({ warn: { code: msg.code, message: msg.message } });
    } else if (msg.type === 'error') {
      set({ status: 'error', warn: { code: msg.code, message: msg.message } });
    }
  },
}));
