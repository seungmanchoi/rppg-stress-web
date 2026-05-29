import { useEffect, useRef, useState } from 'react';
import { createWsClient, type WsClient } from '@/shared/api/ws-client';
import { APP_CONFIG } from '@/shared/config/app-config';
import { useSessionStore } from '@/features/measurement-session';
import type { Mode } from '@/entities/measurement';

export function useMetricsStream(mode: Mode | null) {
  const apply = useSessionStore((s) => s.applyServer);
  const setStatus = useSessionStore((s) => s.setStatus);
  const [ws, setWs] = useState<WsClient | null>(null);
  const closeRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (!mode) return;
    const client = createWsClient(APP_CONFIG.wsUrl, {
      onOpen: () => client.send({ type: 'start', mode, fps: APP_CONFIG.targetFps }),
      onMessage: (msg) => apply(msg),
      onClose: () => {
        const cur = useSessionStore.getState().status;
        if (cur === 'measuring') setStatus('finalizing');
        else if (cur !== 'done' && cur !== 'error') setStatus('done');
      },
      onError: () => setStatus('error'),
    });
    setWs(client);
    closeRef.current = () => client.close();
    return () => closeRef.current?.();
  }, [mode, apply, setStatus]);

  return ws;
}
