import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MetricCard } from '@/entities/stress-metric/ui/MetricCard';

describe('MetricCard', () => {
  it('renders title, value, and reliability badge text', () => {
    render(<MetricCard title="RMSSD" value="42.1" reliability="high" />);
    expect(screen.getByText('RMSSD')).toBeInTheDocument();
    expect(screen.getByText('42.1')).toBeInTheDocument();
    expect(screen.getByText(/높음/)).toBeInTheDocument();
  });
});
