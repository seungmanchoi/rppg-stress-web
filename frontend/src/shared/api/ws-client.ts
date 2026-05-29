import type { ClientMessage, ServerMessage } from './ws-protocol';

export interface WsClientOpts {
  onOpen?: () => void;
  onClose?: () => void;
  onError?: (err: unknown) => void;
  onMessage?: (msg: ServerMessage) => void;
}

export interface WsClient {
  send(msg: ClientMessage): void;
  sendBinary(data: ArrayBuffer | Blob): void;
  close(): void;
}

export function createWsClient(url: string, opts: WsClientOpts): WsClient {
  const ws = new WebSocket(url);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => opts.onOpen?.();
  ws.onclose = () => opts.onClose?.();
  ws.onerror = (e) => opts.onError?.(e);
  ws.onmessage = (e) => {
    if (typeof e.data !== 'string') return;
    try {
      const parsed = JSON.parse(e.data) as ServerMessage;
      opts.onMessage?.(parsed);
    } catch {
      // ignore
    }
  };
  const client: WsClient & { _ws: WebSocket } = {
    _ws: ws,
    send(msg) {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
    },
    sendBinary(data) {
      if (ws.readyState === WebSocket.OPEN) ws.send(data);
    },
    close() {
      if (ws.readyState !== WebSocket.CLOSED) ws.close();
    },
  };
  return client;
}
