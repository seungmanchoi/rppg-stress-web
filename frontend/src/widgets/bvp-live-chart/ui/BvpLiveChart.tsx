import { useEffect, useRef } from 'react';

export interface BvpLiveChartProps {
  samples: number[];
  width?: number;
  height?: number;
  color?: string;
}

export function BvpLiveChart({ samples, width = 640, height = 140, color = '#10b981' }: BvpLiveChartProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0b1020';
    ctx.fillRect(0, 0, width, height);

    if (samples.length < 2) return;
    const n = samples.length;
    let min = Infinity;
    let max = -Infinity;
    for (const v of samples) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const range = max - min || 1;
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * width;
      const y = height - ((samples[i] - min) / range) * (height - 8) - 4;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [samples, width, height, color]);

  return <canvas ref={canvasRef} style={{ borderRadius: 8 }} />;
}
