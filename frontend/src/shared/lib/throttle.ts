export function rafThrottle<T extends (...args: never[]) => void>(fn: T): T {
  let scheduled = false;
  let lastArgs: unknown[] | null = null;
  return ((...args: unknown[]) => {
    lastArgs = args;
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        if (lastArgs) fn(...(lastArgs as Parameters<T>));
      });
    }
  }) as unknown as T;
}
