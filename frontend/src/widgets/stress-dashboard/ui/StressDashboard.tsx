import { MetricCard } from '@/entities/stress-metric';
import { Gauge } from '@/shared/ui/Gauge';
import { CATEGORY_COLOR } from '@/shared/config/stress-thresholds';
import type { MetricsPayload } from '@/shared/api/ws-protocol';

export function StressDashboard({ metrics }: { metrics: MetricsPayload | null }) {
  if (!metrics) {
    return (
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
        <MetricCard title="RMSSD 스코어" value="—" reliability="insufficient" />
        <MetricCard title="Baevsky SI" value="—" reliability="insufficient" />
        <MetricCard title="LF/HF" value="—" reliability="insufficient" />
        <MetricCard title="SNS / PNS" value="—" reliability="insufficient" />
      </div>
    );
  }

  const { rmssd, baevsky, lfhf, snsPns } = metrics;
  const rmssdColor =
    rmssd.category && rmssd.category in CATEGORY_COLOR.rmssd
      ? CATEGORY_COLOR.rmssd[rmssd.category as keyof typeof CATEGORY_COLOR.rmssd]
      : '#111827';
  const baevColor =
    baevsky.category && baevsky.category in CATEGORY_COLOR.baevsky
      ? CATEGORY_COLOR.baevsky[baevsky.category as keyof typeof CATEGORY_COLOR.baevsky]
      : '#111827';
  const lfhfColor =
    lfhf.category && lfhf.category in CATEGORY_COLOR.lfhf
      ? CATEGORY_COLOR.lfhf[lfhf.category as keyof typeof CATEGORY_COLOR.lfhf]
      : '#111827';

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
      <MetricCard
        title="RMSSD 스코어"
        value={rmssd.score !== null ? rmssd.score.toFixed(0) : '—'}
        subtitle={rmssd.value !== null ? `RMSSD = ${rmssd.value.toFixed(1)} ms` : undefined}
        color={rmssdColor}
        reliability={rmssd.reliability}
      />
      <MetricCard
        title="Baevsky SI"
        value={baevsky.value !== null ? baevsky.value.toFixed(0) : '—'}
        subtitle={baevsky.category ?? undefined}
        color={baevColor}
        reliability={baevsky.reliability}
      />
      <MetricCard
        title="LF/HF"
        value={lfhf.value !== null ? lfhf.value.toFixed(2) : '—'}
        subtitle={lfhf.category ?? undefined}
        color={lfhfColor}
        reliability={lfhf.reliability}
      />
      <div style={{ border: '1px solid #e5e7eb', borderRadius: 12, padding: 16, background: 'white' }}>
        <div style={{ fontSize: 14, color: '#6b7280', marginBottom: 8 }}>SNS / PNS</div>
        <Gauge value={snsPns.sns ?? 0} label="SNS (교감)" color="#ef4444" />
        <div style={{ height: 8 }} />
        <Gauge value={snsPns.pns ?? 0} label="PNS (부교감)" color="#3b82f6" />
      </div>
    </div>
  );
}
