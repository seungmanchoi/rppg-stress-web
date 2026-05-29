export const CATEGORY_COLOR = {
  rmssd: {
    calm: '#10b981',
    normal: '#84cc16',
    moderate: '#f59e0b',
    high: '#ef4444',
  },
  baevsky: {
    very_calm: '#10b981',
    normal: '#84cc16',
    moderate: '#f59e0b',
    high: '#ef4444',
    very_high: '#b91c1c',
  },
  lfhf: {
    parasympathetic: '#3b82f6',
    balanced: '#10b981',
    sympathetic: '#f59e0b',
    highly_stressed: '#ef4444',
  },
} as const;

export const RELIABILITY_LABEL = {
  insufficient: '데이터 부족',
  low: '낮음 (참고용)',
  medium: '보통',
  high: '높음',
} as const;
