import { useEffect, useRef, useState } from 'react';
import { FaceDetector, FilesetResolver } from '@mediapipe/tasks-vision';
import type { BBox } from '../lib/crop-roi';

export interface FaceDetectorAPI {
  detect(video: HTMLVideoElement): BBox | null;
  ready: boolean;
}

export function useFaceDetector(): FaceDetectorAPI {
  const detRef = useRef<FaceDetector | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let alive = true;
    (async () => {
      const fileset = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm',
      );
      const detector = await FaceDetector.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
        },
        runningMode: 'VIDEO',
      });
      if (!alive) return;
      detRef.current = detector;
      setReady(true);
    })().catch((err) => console.error('FaceDetector init failed', err));
    return () => {
      alive = false;
      detRef.current?.close();
    };
  }, []);

  return {
    ready,
    detect(video: HTMLVideoElement): BBox | null {
      const det = detRef.current;
      if (!det || video.readyState < 2) return null;
      const result = det.detectForVideo(video, performance.now());
      const first = result?.detections?.[0]?.boundingBox;
      if (!first) return null;
      return {
        x: first.originX,
        y: first.originY,
        w: first.width,
        h: first.height,
      };
    },
  };
}
