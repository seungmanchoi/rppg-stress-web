export function Gauge({
  value,
  label,
  color = '#3b82f6',
}: {
  value: number;
  label: string;
  color?: string;
}) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <div style={{ fontSize: 12, color: '#6b7280' }}>{label}</div>
      <div
        style={{
          height: 8,
          width: 160,
          background: '#e5e7eb',
          borderRadius: 4,
          overflow: 'hidden',
        }}
      >
        <div style={{ width: `${pct}%`, height: '100%', background: color }} />
      </div>
      <div style={{ fontSize: 14, fontWeight: 600 }}>{pct}%</div>
    </div>
  );
}
