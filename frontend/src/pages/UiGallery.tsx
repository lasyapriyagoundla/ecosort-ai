import { Camera, Inbox } from "lucide-react";
import { useState } from "react";
import { ComboGroup, Combobox } from "../components/ui/combobox";
import { ImageCompare } from "../components/ImageCompare";
import { OverlayToggles } from "../components/OverlayToggles";
import { PageHeader } from "../components/Layout";
import { Badge, StatusBadge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { type Column, DataTable } from "../components/ui/data-table";
import { Dialog, DialogContent, DialogTrigger } from "../components/ui/dialog";
import { Alert, EmptyState, StatTile } from "../components/ui/feedback";
import { Checkbox, SegmentedControl, Switch, Textarea } from "../components/ui/form";
import { CopyButton, Kbd, ProgressBar, RelativeTime } from "../components/ui/extras";
import { Input, Label, Select } from "../components/ui/input";
import { Skeleton } from "../components/ui/skeleton";
import { ProgressSteps } from "../components/ui/steps";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../components/ui/tabs";
import { useToast } from "../components/ui/toast";
import { Tooltip } from "../components/ui/tooltip";
import { backend } from "../lib/backend";

const GROUPS: ComboGroup[] = [
  { heading: "Homes", items: [{ value: "a", label: "Household kitchen bin" }, { value: "b", label: "Home composter" }] },
  { heading: "Food", items: [{ value: "c", label: "Restaurant kitchen" }, { value: "d", label: "Food court" }] },
];
interface Row { id: string; name: string; n: number; decision: "clean" | "needs_review" | "contaminated" }
const ROWS: Row[] = [
  { id: "1", name: "Cafeteria / canteen", n: 4, decision: "contaminated" }, { id: "2", name: "Office pantry", n: 0, decision: "clean" },
  { id: "3", name: "Hostel kitchen", n: 1, decision: "needs_review" }, { id: "4", name: "Food court", n: 7, decision: "contaminated" },
];
const COLS: Column<Row>[] = [
  { id: "name", header: "Bin", cell: (r) => r.name, sort: (a, b) => a.name.localeCompare(b.name), text: (r) => r.name },
  { id: "n", header: "Items", cell: (r) => r.n, numeric: true, sort: (a, b) => a.n - b.n },
  { id: "d", header: "Result", cell: (r) => <StatusBadge value={r.decision} /> },
];

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return <Card className="space-y-3"><h2>{title}</h2>{children}</Card>;
}

/** Development-only page (#/ui) that shows every component once. */
export function UiGalleryPage() {
  const toast = useToast();
  const [seg, setSeg] = useState("a");
  const [bin, setBin] = useState("");
  const [boxes, setBoxes] = useState(true);
  const [tint, setTint] = useState(true);
  const [step, setStep] = useState(2);
  const sample = backend.samplePhotoUrl("locked-061");
  const overlay = sample.replace(/\.jpg$/, "_overlay.jpg");
  return (
    <div className="space-y-6">
      <PageHeader title="Component gallery" lead="Every building block of the interface. Visible in development only." />
      <Block title="Buttons">
        <div className="flex flex-wrap items-center gap-2">
          <Button>Primary</Button><Button variant="secondary">Secondary</Button><Button variant="ghost">Ghost</Button><Button variant="destructive">Destructive</Button>
          <Button size="sm">Small</Button><Button size="lg">Large</Button><Button loading>Loading</Button><Button disabled>Disabled</Button>
          <Button variant="secondary" size="icon" aria-label="Camera"><Camera className="size-5" aria-hidden /></Button>
        </div>
      </Block>
      <Block title="Badges and status">
        <div className="flex flex-wrap gap-2"><StatusBadge value="clean" /><StatusBadge value="needs_review" /><StatusBadge value="contaminated" /><StatusBadge value="running" /><Badge>Neutral</Badge><Badge tone="accent">Accent</Badge></div>
      </Block>
      <Block title="Form controls">
        <div className="grid gap-4 md:grid-cols-2">
          <div><Label htmlFor="g-input">Input</Label><Input id="g-input" placeholder="Block C – 2nd floor" /></div>
          <div><Label htmlFor="g-select">Select with groups</Label>
            <Select id="g-select"><optgroup label="Homes"><option>Household kitchen bin</option></optgroup><optgroup label="Food"><option>Food court</option></optgroup></Select></div>
          <div><Label htmlFor="g-combo">Combobox</Label><Combobox id="g-combo" value={bin} onChange={setBin} groups={GROUPS} placeholder="Choose a bin" emptyLabel="No specific bin" /></div>
          <div><Label htmlFor="g-text">Textarea</Label><Textarea id="g-text" placeholder="Add a note" /></div>
          <Checkbox id="g-check" label="Remember this bin" defaultChecked />
          <Switch id="g-switch" label="Show boxes" defaultChecked />
          <SegmentedControl label="View" value={seg} onChange={setSeg} options={[{ value: "a", label: "Focus" }, { value: "b", label: "List" }]} />
        </div>
      </Block>
      <Block title="Tabs, tooltip, dialog, toast, kbd, copy">
        <Tabs defaultValue="one"><TabsList><TabsTrigger value="one">All</TabsTrigger><TabsTrigger value="two">Contaminated</TabsTrigger></TabsList><TabsContent value="one" className="pt-3 text-muted">First tab</TabsContent><TabsContent value="two" className="pt-3 text-muted">Second tab</TabsContent></Tabs>
        <div className="flex flex-wrap items-center gap-3">
          <Tooltip label="A short hint"><Button variant="secondary">Hover me</Button></Tooltip>
          <Dialog><DialogTrigger asChild><Button variant="secondary">Open dialog</Button></DialogTrigger><DialogContent title="Add your own bin"><p className="text-muted">Dialog content goes here.</p></DialogContent></Dialog>
          <Button variant="secondary" onClick={() => toast({ text: "Confirmed.", action: { label: "Undo", run: () => undefined } })}>Show toast</Button>
          <span className="text-sm text-muted">Press <Kbd>C</Kbd> to confirm</span><CopyButton text="locked-061" label="Copy ID" />
          <RelativeTime iso={new Date(Date.now() - 125_000).toISOString()} className="text-sm text-muted" />
        </div>
      </Block>
      <Block title="Alerts">
        <Alert tone="info" title="Info">What the app is telling you.</Alert><Alert tone="success" title="Success">It worked.</Alert>
        <Alert tone="warning" title="Warning">Read this with care.</Alert><Alert tone="error" title="Error">What happened and what to do next.</Alert>
      </Block>
      <Block title="Progress">
        <ProgressSteps steps={["Upload", "Queue", "Analyse", "Result"]} current={step} />
        <div className="flex gap-2"><Button size="sm" variant="secondary" onClick={() => setStep((s) => Math.min(4, s + 1))}>Next step</Button><Button size="sm" variant="ghost" onClick={() => setStep(0)}>Reset</Button></div>
        <ProgressBar value={62} label="Download" />
      </Block>
      <Block title="Stat tiles, skeleton, empty state">
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <StatTile value="96.41%" label="mIoU" help="Mean intersection over union on the locked test." />
          <StatTile value="12" label="Checks" delta={{ text: "+3 vs last week", good: null }} />
          <StatTile value="18%" label="Contamination rate" delta={{ text: "−2 pts", good: true }} />
          <Skeleton className="h-28" />
        </div>
        <p className="text-sm text-muted">The empty block in the fourth tile is a loading skeleton.</p>
        <EmptyState icon={Inbox} title="All caught up" action={<Button variant="secondary">Check a bin</Button>}>Nothing is waiting for review.</EmptyState>
      </Block>
      <Block title="Data table">
        <DataTable caption="Example rows" rows={ROWS} columns={COLS} rowKey={(r) => r.id} searchable searchLabel="Search bins" pageSize={3} />
      </Block>
      <Block title="Image compare">
        <ImageCompare before={sample} after={overlay} width={1152} height={648} beforeAlt="Photo" afterAlt="Model result" showBoxes={boxes}
          boxes={[{ id: 1, x: 400, y: 300, w: 120, h: 90 }]} />
        <OverlayToggles boxes={boxes} tint={tint} onBoxes={setBoxes} onTint={setTint} />
      </Block>
    </div>
  );
}
