import { describe, it, expect } from 'vitest';
import { reliabilityHint } from '@/entities/measurement/lib/reliability';

describe('reliabilityHint', () => {
  it('returns Korean label for known levels', () => {
    expect(reliabilityHint('high')).toMatch(/높음/);
    expect(reliabilityHint('low')).toMatch(/참고/);
    expect(reliabilityHint('insufficient')).toMatch(/부족/);
  });
});
