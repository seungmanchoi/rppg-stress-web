import { APP_CONFIG } from '@/shared/config/app-config';

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function squareExpand(bbox: BBox, padRatio = 0.2): BBox {
  const cx = bbox.x + bbox.w / 2;
  const cy = bbox.y + bbox.h / 2;
  const half = (Math.max(bbox.w, bbox.h) * (1 + padRatio)) / 2;
  return { x: cx - half, y: cy - half, w: half * 2, h: half * 2 };
}

export function cropToCanvas(
  source: HTMLVideoElement,
  bbox: BBox,
  size = APP_CONFIG.roiSize,
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2d context unavailable');
  ctx.drawImage(source, bbox.x, bbox.y, bbox.w, bbox.h, 0, 0, size, size);
  return canvas;
}
