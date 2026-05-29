import { Link } from 'react-router-dom';
import { Button } from '@/shared/ui/Button';

export function HomePage() {
  return (
    <div style={{ maxWidth: 720, margin: '64px auto', padding: 24 }}>
      <h1 style={{ fontSize: 28, marginBottom: 12 }}>rPPG Stress Web</h1>
      <p style={{ color: '#374151', lineHeight: 1.6 }}>
        웹캠으로 30초간 얼굴을 비추면 open-rppg FacePhys 모델이 BVP 신호를 추출하고,
        4가지 스트레스 지표(RMSSD 스코어 · Baevsky SI · LF/HF · SNS/PNS)를 보여줍니다.
      </p>
      <div style={{ display: 'flex', gap: 12, marginTop: 24 }}>
        <Link to="/realtime">
          <Button>실시간 모드 시작</Button>
        </Link>
        <Link to="/video">
          <Button style={{ background: '#374151' }}>비디오 모드 시작</Button>
        </Link>
      </div>
      <div style={{ marginTop: 32, color: '#6b7280', fontSize: 13 }}>
        실시간 = 측정 중 라이브 갱신 · 비디오 = 30초 후 결과 페이지로 이동
      </div>
    </div>
  );
}
