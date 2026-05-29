import { RELIABILITY_LABEL } from '@/shared/config/stress-thresholds';

export function reliabilityHint(r: keyof typeof RELIABILITY_LABEL): string {
  return RELIABILITY_LABEL[r];
}
