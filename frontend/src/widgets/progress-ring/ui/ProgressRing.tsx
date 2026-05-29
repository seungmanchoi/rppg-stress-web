import { APP_CONFIG } from '@/shared/config/app-config';

export function ProgressRing({ progress }: { progress: number }) {
  const pct = Math.round(progress * 100);
  const remaining = Math.max(0, APP_CONFIG.durationSec * (1 - progress));
  return (
    <div style={{ textAlign: 'center' }}>
      <div style={{ fontSize: 14, color: '#6b7280' }}>측정 진행</div>
      <div style={{ fontSize: 36, fontWeight: 700 }}>{pct}%</div>
      <div style={{ fontSize: 13, color: '#6b7280' }}>남은 {remaining.toFixed(1)}s</div>
    </div>
  );
}
