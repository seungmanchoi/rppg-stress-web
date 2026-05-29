export type Status = 'idle' | 'preparing' | 'measuring' | 'finalizing' | 'done' | 'error';
export type Mode = 'realtime' | 'video';

export interface MetricSnapshotBase {
  reliability: 'insufficient' | 'low' | 'medium' | 'high';
}
