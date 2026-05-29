import { describe, it, expect, vi, beforeEach } from 'vitest';
import { createWsClient } from '@/shared/api/ws-client';

class FakeWebSocket {
  static OPEN = 1;
  static CLOSED = 3;
  readyState = 0;
  onopen?: () => void;
  onmessage?: (e: { data: string | ArrayBuffer }) => void;
  onclose?: () => void;
  onerror?: (e: unknown) => void;
  binaryType = 'arraybuffer';
  sent: Array<string | ArrayBuffer> = [];
  constructor(public url: string) {
    setTimeout(() => {
      this.readyState = 1;
      this.onopen?.();
    }, 0);
  }
  send(data: string | ArrayBuffer) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
    this.onclose?.();
  }
}

beforeEach(() => {
  (globalThis as unknown as { WebSocket: typeof FakeWebSocket }).WebSocket = FakeWebSocket;
});

describe('createWsClient', () => {
  it('connects and emits open', async () => {
    const onOpen = vi.fn();
    const client = createWsClient('/ws/measure', { onOpen });
    await new Promise((r) => setTimeout(r, 5));
    expect(onOpen).toHaveBeenCalled();
    client.close();
  });

  it('parses server messages as JSON', async () => {
    const messages: unknown[] = [];
    const client = createWsClient('/ws/measure', { onMessage: (m) => messages.push(m) });
    await new Promise((r) => setTimeout(r, 5));
    const ws = (client as unknown as { _ws: FakeWebSocket })._ws;
    ws.onmessage?.({ data: JSON.stringify({ type: 'ready', fps: 30, duration: 30 }) });
    expect(messages[0]).toEqual({ type: 'ready', fps: 30, duration: 30 });
    client.close();
  });
});
