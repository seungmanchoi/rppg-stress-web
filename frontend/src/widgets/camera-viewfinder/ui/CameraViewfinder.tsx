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
      (async () => {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, frameRate: { ideal: 30 } },
          audio: false,
        });
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        await video.play();
        onReady?.(video);
      })().catch((err) => console.error('camera init', err));
      return () => {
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
