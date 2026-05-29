import type { Status } from '@/entities/measurement';

const LABEL: Record<Status, string> = {
  idle: '대기 중',
  preparing: '카메라/모델 준비 중',
  measuring: '측정 중',
  finalizing: '결과 계산 중',
  done: '완료',
  error: '오류',
};

const COLOR: Record<Status, string> = {
  idle: '#6b7280',
  preparing: '#3b82f6',
  measuring: '#10b981',
  finalizing: '#f59e0b',
  done: '#10b981',
  error: '#ef4444',
};

export function ConnectionBanner({ status }: { status: Status }) {
  return (
    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
      <span
        style={{
          width: 10,
          height: 10,
          borderRadius: '50%',
          background: COLOR[status],
          display: 'inline-block',
        }}
      />
      <span style={{ color: '#374151', fontSize: 14 }}>{LABEL[status]}</span>
    </div>
  );
}
