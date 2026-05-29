import { Badge } from '@/shared/ui/Badge';
import { reliabilityHint } from '@/entities/measurement';
import type { Reliability } from '@/shared/api/ws-protocol';

const COLOR: Record<Reliability, string> = {
  insufficient: '#9ca3af',
  low: '#f59e0b',
  medium: '#3b82f6',
  high: '#10b981',
};

export function ReliabilityBadge({ value }: { value: Reliability }) {
  return <Badge color={COLOR[value]}>{reliabilityHint(value)}</Badge>;
}
