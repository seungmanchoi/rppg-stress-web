import { useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { CameraViewfinder } from '@/widgets/camera-viewfinder';
import { ProgressRing } from '@/widgets/progress-ring';
import { ConnectionBanner } from '@/widgets/connection-banner';
import { BvpLiveChart } from '@/widgets/bvp-live-chart';
import { StressDashboard } from '@/widgets/stress-dashboard';
import { useSessionStore } from '@/features/measurement-session';
import { useFrameStreamer } from '@/features/frame-streamer';
import { useMetricsStream } from '@/features/metrics-receiver';
import { Button } from '@/shared/ui/Button';

export function RealtimePage() {
  const nav = useNavigate();
  const videoRef = useRef<HTMLVideoElement>(null);
  const session = useSessionStore();
  const start = useSessionStore((s) => s.start);
  const reset = useSessionStore((s) => s.reset);

  useEffect(() => {
    start('realtime');
    return () => reset();
  }, [start, reset]);

  const ws = useMetricsStream(session.mode);
  useFrameStreamer({ videoRef, ws, active: session.status === 'measuring' });

  return (
    <div style={{ maxWidth: 1100, margin: '24px auto', padding: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
        <ConnectionBanner status={session.status} />
        <Button onClick={() => nav('/')} style={{ background: '#6b7280' }}>
          홈으로
        </Button>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '480px 1fr', gap: 24 }}>
        <div>
          <CameraViewfinder ref={videoRef} active />
          <div style={{ marginTop: 12 }}>
            <ProgressRing progress={session.progress} />
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <BvpLiveChart samples={session.bvpSamples} />
          <StressDashboard metrics={session.metrics} />
          {session.warn && (
            <div style={{ color: '#b45309', fontSize: 13 }}>
              ⚠ {session.warn.message || session.warn.code}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
