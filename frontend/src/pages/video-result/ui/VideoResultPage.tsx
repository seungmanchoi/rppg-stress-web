import { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useSessionStore } from '@/features/measurement-session';
import { BvpLiveChart } from '@/widgets/bvp-live-chart';
import { StressDashboard } from '@/widgets/stress-dashboard';
import { Button } from '@/shared/ui/Button';

export function VideoResultPage() {
  const nav = useNavigate();
  const finalBvp = useSessionStore((s) => s.finalBvp);
  const metrics = useSessionStore((s) => s.metrics);
  const hr = useSessionStore((s) => s.hr);
  const reset = useSessionStore((s) => s.reset);

  useEffect(() => {
    if (!finalBvp || !metrics) {
      nav('/video', { replace: true });
    }
  }, [finalBvp, metrics, nav]);

  if (!finalBvp || !metrics) return null;

  return (
    <div style={{ maxWidth: 1000, margin: '24px auto', padding: 16 }}>
      <h2 style={{ marginBottom: 12 }}>측정 결과</h2>
      <div style={{ marginBottom: 8 }}>심박수: {hr ? `${hr.toFixed(1)} BPM` : '—'}</div>
      <BvpLiveChart samples={finalBvp} />
      <div style={{ height: 16 }} />
      <StressDashboard metrics={metrics} />
      <div style={{ marginTop: 16, display: 'flex', gap: 8 }}>
        <Button
          onClick={() => {
            reset();
            nav('/video');
          }}
        >
          다시 측정
        </Button>
        <Button
          onClick={() => {
            reset();
            nav('/');
          }}
          style={{ background: '#6b7280' }}
        >
          홈으로
        </Button>
      </div>
    </div>
  );
}
