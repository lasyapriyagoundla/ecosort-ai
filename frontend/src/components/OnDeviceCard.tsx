import { Download } from "lucide-react";
import { useEffect } from "react";
import { backend } from "../lib/backend";
import { downloadOnDeviceModel, warmOnDeviceModel } from "../lib/onDevice";
import { useOnDevice } from "../hooks/useOnDevice";
import { Button } from "./ui/button";
import { Card } from "./ui/card";
import { Alert } from "./ui/feedback";
import { ProgressBar } from "./ui/extras";

const mb = (n: number) => (n / 1e6).toFixed(1);

/** Browser-only site: lets the visitor download the on-device model once, so any bin photo can be analysed. */
export function OnDeviceCard() {
  const s = useOnDevice();
  useEffect(() => { void warmOnDeviceModel(); }, []); // already stored on this device: load it without asking again
  if (backend.kind !== "browser" || s.status === "unsupported") return null;
  const busy = s.status === "downloading" || s.status === "loading";
  const ready = s.status === "ready";
  const pct = s.total ? (100 * s.received) / s.total : 0;
  return (
    <Card aria-labelledby="ondevice-h" data-testid="ondevice-card">
      <h2 id="ondevice-h" className="t-h3">Analyse your own photo on this device</h2>
      <p className="mt-1 text-sm text-muted">
        {ready ? "The model is ready. Any bin photo you add is analysed here, and your photos never leave this device."
          : "A one-time download, then it is kept on this device. Your photos never leave this device."}
      </p>
      {!ready && (
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <Button variant="secondary" className="h-auto min-h-10 max-w-full whitespace-normal py-2 text-left" onClick={() => void downloadOnDeviceModel()} disabled={busy} loading={busy}>
            {!busy && <Download className="size-4" aria-hidden />}
            {s.status === "loading" ? "Starting the model…" : s.status === "downloading" ? "Downloading…" : s.status === "error" ? "Try again" : "Download model (one-time, about 274 MB)"}
          </Button>
          {s.status === "downloading" && (
            <div className="min-w-[12rem] flex-1">
              <ProgressBar value={pct} label="Model download" />
              <p className="tnum mt-1 text-xs text-muted" aria-live="off">{mb(s.received)} of {mb(s.total)} MB</p>
            </div>
          )}
        </div>
      )}
      {s.status === "error" && s.error && <div className="mt-3"><Alert title="The on-device model is not ready">{s.error}</Alert></div>}
    </Card>
  );
}
