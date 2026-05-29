import { useEffect, useRef } from 'react';
import { APP_CONFIG } from '@/shared/config/app-config';
import {
  useFaceDetector,
  squareExpand,
  cropToCanvas,
  canvasToJpegBlob,
} from '@/features/face-detection';
import type { WsClient } from '@/shared/api/ws-client';

export interface FrameStreamerOpts {
  videoRef: React.RefObject<HTMLVideoElement>;
  ws: WsClient | null;
  active: boolean;
}

export function useFrameStreamer({ videoRef, ws, active }: FrameStreamerOpts) {
  const detector = useFaceDetector();
  const interval = 1000 / APP_CONFIG.targetFps;
  const lastSentRef = useRef(0);

  useEffect(() => {
    if (!active || !ws || !detector.ready) return;
    let raf = 0;
    const tick = async (t: number) => {
      raf = requestAnimationFrame(tick);
      if (t - lastSentRef.current < interval) return;
      lastSentRef.current = t;

      const video = videoRef.current;
      if (!video) return;
      const bbox = detector.detect(video);
      if (!bbox) return;

      const square = squareExpand(bbox, 0.2);
      const canvas = cropToCanvas(video, square);
      const blob = await canvasToJpegBlob(canvas);
      const buf = await blob.arrayBuffer();
      ws.sendBinary(buf);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, ws, detector.ready, interval, videoRef, detector]);

  return { ready: detector.ready };
}
