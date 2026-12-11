import { ChevronDown, Lightbulb } from "lucide-react";
import { useCallback, useState } from "react";
import { BinSelect } from "../components/BinSelect";
import { PageHeader } from "../components/Layout";
import { OnDeviceCard } from "../components/OnDeviceCard";
import { SampleGallery } from "../components/SampleGallery";
import { StepCard } from "../components/StepCard";
import { StepProgress } from "../components/StepProgress";
import { UploadZone } from "../components/UploadZone";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { Dialog, DialogContent } from "../components/ui/dialog";
import { Alert } from "../components/ui/feedback";
import { Skeleton } from "../components/ui/skeleton";
import { useAnalyse } from "../hooks/useAnalyse";
import { useOnDevice } from "../hooks/useOnDevice";
import { downloadOnDeviceModel } from "../lib/onDevice";
import { samplePhotoBlob, useSampleCards, type SampleCard } from "../samples";

export function CheckPage() {
  const cards = useSampleCards();
  const [binId, setBinId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [samples, setSamples] = useState(false);
  const { step, error, refused, run, busy } = useAnalyse();
  const od = useOnDevice();
  const demoOnly = !!refused && refused.includes("locked-test photos");
  const onFile = useCallback((f: File | null) => setFile(f), []);

  async function trySample(c: SampleCard) {
    setSamples(false);
    await run(await samplePhotoBlob(c.id), binId || null);
  }

  return (
    <>
      <PageHeader eyebrow="Analyse a photo" title="Check a bin" lead="Three steps: choose the bin, add a photo, get the result. EcoSort AI marks every non-organic item and says what to do." />
      <div className="grid gap-6 lg:grid-cols-[1fr_21rem]">
        <div className="space-y-5">
          <StepCard n={1} title="Choose the bin" hint="Optional. It lets you compare bins later." done={!!binId}>
            <BinSelect value={binId} onChange={setBinId} />
          </StepCard>
          <StepCard n={2} title="Add a photo" hint="An open bin, photographed from above." done={!!file}>
            <UploadZone file={file} onFile={onFile} />
            <details className="group mt-3 rounded-card border border-line bg-surface-2 px-4 py-2.5 text-sm" data-testid="photo-tips">
              <summary className="flex min-h-9 cursor-pointer list-none items-center gap-2 font-medium [&::-webkit-details-marker]:hidden">
                <Lightbulb className="size-4 text-accent-text" aria-hidden />How to take a good photo
                <ChevronDown className="ml-auto size-4 text-muted transition-transform group-open:rotate-180" aria-hidden />
              </summary>
              <ul className="mt-2 list-disc space-y-1 pb-1 pl-5 text-muted">
                <li>From directly above.</li><li>Fill the frame with waste only.</li><li>No bin walls or floor.</li><li>Landscape.</li><li>Good light.</li>
              </ul>
            </details>
          </StepCard>
          <StepCard n={3} title="Analyse" hint="The model labels every pixel, then boxes each non-organic item.">
            <div className="space-y-4">
              <Button size="lg" disabled={!file || busy} loading={busy} onClick={() => file && void run(file, binId || null)} data-testid="analyse-btn">
                {file ? "Analyse photo" : "Add a photo to continue"}
              </Button>
              <StepProgress step={step} />
              {error && <Alert title="The check did not finish">{error} Check your connection, then try again.</Alert>}
              {refused && (
                <Alert tone="info" title={demoOnly ? "This live demo can analyse the sample photos" : "This photo could not be analysed"}
                  action={<div className="flex flex-wrap gap-2">
                    {demoOnly && od.status !== "unsupported" && (
                      <Button size="sm" className="h-auto max-w-full whitespace-normal py-2 text-left" onClick={() => void downloadOnDeviceModel()} disabled={od.status === "downloading" || od.status === "loading"}>
                        {od.status === "downloading" ? "Downloading…" : "Download model (one-time, about 274 MB)"}
                      </Button>
                    )}
                    <Button variant="secondary" size="sm" onClick={() => setSamples(true)}>Browse sample photos</Button>
                  </div>}>
                  {demoOnly ? "To analyse your own photo, download the on-device model (one-time, about 274 MB). Or pick one of the sample photos." : `${refused} Try another photo, or pick a sample photo.`}
                </Alert>
              )}
            </div>
          </StepCard>
          <OnDeviceCard />
        </div>
        <aside className="space-y-5">
          <Card aria-labelledby="tip-h">
            <h2 id="tip-h" className="flex items-center gap-2 text-base"><Lightbulb className="size-4 text-accent-text" aria-hidden />Tips for a good photo</h2>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-muted">
              <li>Photograph from above.</li><li>Show the whole bin opening.</li><li>Use good light and avoid glare.</li>
            </ul>
          </Card>
          <Card aria-labelledby="samp-h">
            <h2 id="samp-h" className="text-base">No photo handy?</h2>
            <p className="mb-3 mt-1 text-sm text-muted">Try one of the locked-test photos. The model never saw them during training.</p>
            {cards ? <SampleGallery cards={cards} compact limit={4} disabled={busy} onPick={(c) => void trySample(c)} /> : <Skeleton className="h-40" />}
            <Button variant="secondary" className="mt-3 w-full" onClick={() => setSamples(true)} data-testid="browse-samples">Browse all {cards?.length ?? ""} samples</Button>
          </Card>
        </aside>
      </div>
      <Dialog open={samples} onOpenChange={setSamples}>
        <DialogContent title="Sample photos" wide>
          {cards && <SampleGallery cards={cards} disabled={busy} onPick={(c) => void trySample(c)} limit={12} />}
        </DialogContent>
      </Dialog>
    </>
  );
}
