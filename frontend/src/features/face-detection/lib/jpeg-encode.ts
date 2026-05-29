import { APP_CONFIG } from '@/shared/config/app-config';

export async function canvasToJpegBlob(
  canvas: HTMLCanvasElement,
  quality = APP_CONFIG.jpegQuality,
): Promise<Blob> {
  return await new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('toBlob returned null'))),
      'image/jpeg',
      quality,
    );
  });
}
