import { MODEL_H, MODEL_W } from "./pipeline";

export class InvalidPhoto extends Error {}

const MIN_SIDE_PX = 64;
const MODEL_ASPECT = MODEL_W / MODEL_H;

export interface ModelInput {
  rgba: Uint8ClampedArray; // 1152 x 648 x 4
  originalSize: [number, number];
  aspectWarning: boolean;
}

/** Decode a photo (applying phone EXIF rotation) and resize it to the training size, 1152 x 648. */
export async function toModelInput(photo: Blob): Promise<ModelInput> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(photo, { imageOrientation: "from-image" });
  } catch {
    throw new InvalidPhoto("The file is not a readable JPEG, PNG or WebP photo.");
  }
  const { width, height } = bitmap;
  if (Math.min(width, height) < MIN_SIDE_PX) {
    bitmap.close();
    throw new InvalidPhoto(`The photo is too small (${width} x ${height}); each side needs ${MIN_SIDE_PX} px or more.`);
  }
  const canvas = new OffscreenCanvas(MODEL_W, MODEL_H);
  const ctx = canvas.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, MODEL_W, MODEL_H);
  bitmap.close();
  return {
    rgba: ctx.getImageData(0, 0, MODEL_W, MODEL_H).data,
    originalSize: [width, height],
    aspectWarning: Math.abs(width / height / MODEL_ASPECT - 1) > 0.1,
  };
}

/** Class-id mask PNG (values 0, 1, 2) -> Uint8Array. */
export async function decodeMask(url: string): Promise<Uint8Array> {
  const blob = await (await fetch(url)).blob();
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(bitmap, 0, 0);
  const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  bitmap.close();
  const mask = new Uint8Array(rgba.length / 4);
  for (let i = 0; i < mask.length; i++) mask[i] = rgba[i * 4];
  return mask;
}

/** 64 x 36 grey thumbnail, matching the server's replay matcher (OpenCV grey weights, 18 x 18 block mean). */
export function thumbnail(rgba: Uint8ClampedArray): Float32Array {
  const out = new Float32Array(64 * 36);
  for (let ty = 0; ty < 36; ty++) {
    for (let tx = 0; tx < 64; tx++) {
      let sum = 0;
      for (let y = ty * 18; y < ty * 18 + 18; y++) {
        for (let x = tx * 18; x < tx * 18 + 18; x++) {
          const j = (y * MODEL_W + x) * 4;
          sum += (rgba[j] * 4899 + rgba[j + 1] * 9617 + rgba[j + 2] * 1868 + 8192) >> 14;
        }
      }
      out[ty * 64 + tx] = Math.round(sum / 324);
    }
  }
  return out;
}

export function thumbDistance(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

export async function rgbaToBlob(rgba: Uint8ClampedArray, type: "image/png" | "image/jpeg", quality = 0.9): Promise<Blob> {
  const canvas = new OffscreenCanvas(MODEL_W, MODEL_H);
  canvas.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(rgba), MODEL_W, MODEL_H), 0, 0);
  return canvas.convertToBlob({ type, quality });
}

export async function overlayBlob(
  tinted: Uint8ClampedArray,
  draw: (ctx: OffscreenCanvasRenderingContext2D) => void,
): Promise<Blob> {
  const canvas = new OffscreenCanvas(MODEL_W, MODEL_H);
  const ctx = canvas.getContext("2d")!;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(tinted), MODEL_W, MODEL_H), 0, 0);
  draw(ctx);
  return canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 });
}
