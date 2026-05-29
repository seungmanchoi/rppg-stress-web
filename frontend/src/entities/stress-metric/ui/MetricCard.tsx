import { Card } from '@/shared/ui/Card';
import { ReliabilityBadge } from './ReliabilityBadge';
import type { Reliability } from '@/shared/api/ws-protocol';

export function MetricCard(props: {
  title: string;
  value: string;
  subtitle?: string;
  color?: string;
  reliability: Reliability;
}) {
  const { title, value, subtitle, color = '#111827', reliability } = props;
  return (
    <Card>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ fontSize: 14, color: '#6b7280' }}>{title}</div>
        <ReliabilityBadge value={reliability} />
      </div>
      <div style={{ fontSize: 32, fontWeight: 700, color, marginTop: 8 }}>{value}</div>
      {subtitle && <div style={{ fontSize: 13, color: '#374151', marginTop: 2 }}>{subtitle}</div>}
    </Card>
  );
}
