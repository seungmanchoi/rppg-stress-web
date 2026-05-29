import { useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { CameraViewfinder } from '@/widgets/camera-viewfinder';
import { ProgressRing } from '@/widgets/progress-ring';
import { ConnectionBanner } from '@/widgets/connection-banner';
import { useSessionStore } from '@/features/measurement-session';
import { useFrameStreamer } from '@/features/frame-streamer';
import { useMetricsStream } from '@/features/metrics-receiver';
import { Button } from '@/shared/ui/Button';

export function VideoCapturePage() {
  const nav = useNavigate();
  const videoRef = useRef<HTMLVideoElement>(null);
  const session = useSessionStore();
  const start = useSessionStore((s) => s.start);

  useEffect(() => {
    start('video');
  }, [start]);

  const ws = useMetricsStream(session.mode);
  useFrameStreamer({ videoRef, ws, active: session.status === 'measuring' });

  useEffect(() => {
    if (session.status === 'done') nav('/video/result');
  }, [session.status, nav]);

  return (
    <div style={{ maxWidth: 720, margin: '24px auto', padding: 16, textAlign: 'center' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
        <ConnectionBanner status={session.status} />
        <Button onClick={() => nav('/')} style={{ background: '#6b7280' }}>
          취소
        </Button>
      </div>
      <CameraViewfinder ref={videoRef} active />
      <div style={{ marginTop: 16 }}>
        <ProgressRing progress={session.progress} />
      </div>
      <div style={{ marginTop: 12, color: '#6b7280', fontSize: 13 }}>
        측정 완료 후 결과 페이지로 자동 이동합니다.
      </div>
    </div>
  );
}
