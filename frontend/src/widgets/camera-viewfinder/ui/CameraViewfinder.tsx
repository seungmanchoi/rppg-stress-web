import { forwardRef, useEffect, useRef } from 'react';

export interface CameraViewfinderProps {
  active: boolean;
  onReady?: (video: HTMLVideoElement) => void;
}

export const CameraViewfinder = forwardRef<HTMLVideoElement, CameraViewfinderProps>(
  function CameraViewfinder({ active, onReady }, ref) {
    const localRef = useRef<HTMLVideoElement>(null);
    const videoRef = (ref as React.RefObject<HTMLVideoElement>) || localRef;

    useEffect(() => {
      if (!active) return;
      let stream: MediaStream | null = null;
      let cancelled = false;

      (async () => {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, frameRate: { ideal: 30 } },
            audio: false,
          });
        } catch (err) {
          if (!cancelled) console.error('camera init', err);
          return;
        }
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const video = videoRef.current;
        if (!video) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        video.srcObject = stream;
        try {
          await video.play();
        } catch (err) {
          // StrictMode double-mount cancels the first play() before resolving.
          // Other AbortError causes (tab switch, etc.) are also harmless here.
          if ((err as DOMException)?.name !== 'AbortError') {
            if (!cancelled) console.error('camera play', err);
          }
          return;
        }
        if (!cancelled) onReady?.(video);
      })();

      return () => {
        cancelled = true;
        stream?.getTracks().forEach((t) => t.stop());
      };
    }, [active, onReady, videoRef]);

    return (
      <video
        ref={videoRef}
        playsInline
        muted
        style={{
          width: 480,
          height: 360,
          background: '#000',
          borderRadius: 12,
          objectFit: 'cover',
        }}
      />
    );
  },
);
