import { Camera, ImagePlus } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { cn } from "../utils";
import { Button } from "./ui/button";

const prettySize = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);

/** Drop zone, file picker, camera (phones) and paste. Shows an instant preview once a photo is chosen. */
export function UploadZone({ file, onFile }: { file: File | null; onFile: (f: File | null) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const camera = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!file) return setUrl(null);
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);

  useEffect(() => {
    const on = (e: ClipboardEvent) => {
      const img = [...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"));
      if (img) (e.preventDefault(), onFile(img));
    };
    document.addEventListener("paste", on);
    return () => document.removeEventListener("paste", on);
  }, [onFile]);

  const pick = (f: File | undefined) => f && onFile(f);
  const inputs = (
    <>
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" hidden aria-label="Choose a photo file" data-testid="file-input" onChange={(e) => (pick(e.target.files?.[0]), (e.target.value = ""))} />
      <input ref={camera} type="file" accept="image/*" capture="environment" hidden aria-label="Take a photo with the camera" onChange={(e) => (pick(e.target.files?.[0]), (e.target.value = ""))} />
    </>
  );

  if (file && url) {
    return (
      <div>
        <div className="overflow-hidden rounded-card border border-line bg-surface-2" style={{ aspectRatio: "16 / 9" }}>
          <img src={url} alt="Preview of the selected photo" className="size-full object-contain" data-testid="upload-preview" />
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2">
          <span className="min-w-0 flex-1 truncate text-sm"><span className="mono">{file.name}</span> <span className="tnum text-muted">· {prettySize(file.size)}</span></span>
          <Button variant="secondary" size="sm" onClick={() => onFile(null)}>Change photo</Button>
        </div>
        {inputs}
      </div>
    );
  }
  return (
    <div>
      <div role="button" tabIndex={0} data-testid="upload-zone"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), input.current?.click())}
        onDragOver={(e) => (e.preventDefault(), setOver(true))} onDragLeave={() => setOver(false)}
        onDrop={(e) => (e.preventDefault(), setOver(false), pick(e.dataTransfer.files[0]))}
        className={cn("grid min-h-52 place-items-center rounded-card border-2 border-dashed px-4 py-8 text-center transition-colors duration-150",
          over ? "border-accent bg-accent-soft" : "border-line bg-surface-2 hover:border-muted")}>
        <div>
          <ImagePlus className="mx-auto size-9 text-accent-text" aria-hidden />
          <p className="mt-2 font-medium">Drop a photo here, or <span className="underline">choose a file</span></p>
          <p className="mt-1 text-sm text-muted">JPEG, PNG or WebP, up to 15 MB. You can also paste an image with Ctrl+V.</p>
        </div>
      </div>
      <div className="mt-3 md:hidden">
        <Button variant="secondary" className="w-full" onClick={() => camera.current?.click()} data-testid="take-photo"><Camera className="size-4" aria-hidden />Take photo</Button>
      </div>
      {inputs}
    </div>
  );
}
