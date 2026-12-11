import { Pencil, Plus, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";
import { byBin as analyticsBins } from "../analytics";
import { useBins, useRefreshBins } from "../bins-context";
import { AddBinDialog } from "../components/BinSelect";
import { PageHeader } from "../components/Layout";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { DataTable, type Column } from "../components/ui/data-table";
import { Dialog, DialogContent } from "../components/ui/dialog";
import { Alert } from "../components/ui/feedback";
import { Input, Label } from "../components/ui/input";
import { PageSkeleton } from "../components/ui/skeleton";
import { useToast } from "../components/ui/toast";
import { errorText, fmt, useLoad } from "../helpers";
import { backend } from "../lib/backend";
import { DEFAULT_BINS } from "../lib/localBackend";
import type { Bin } from "../lib/types";

const DEFAULT_IDS = new Set(DEFAULT_BINS.map((b) => b.id));
interface Row { bin: Bin; mine: boolean; checks: number; rate: number | null }

export function BinsPage() {
  const bins = useBins();
  const refresh = useRefreshBins();
  const toast = useToast();
  const { data: list, error, reload } = useLoad(() => backend.list({ limit: 200 }));
  const [adding, setAdding] = useState(false);
  const [renaming, setRenaming] = useState<Bin | null>(null);
  const [deleting, setDeleting] = useState<Bin | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);

  const rows = useMemo<Row[]>(() => {
    const stats = new Map(analyticsBins(list?.items ?? [], bins.map((b) => b.id)).map((r) => [r.binId, r]));
    return bins.map((bin) => ({ bin, mine: !DEFAULT_IDS.has(bin.id), checks: stats.get(bin.id)?.checks ?? 0, rate: stats.get(bin.id)?.rate ?? null }));
  }, [bins, list]);

  async function run(action: () => Promise<unknown>, done: string, close: () => void) {
    setBusy(true);
    try {
      await action();
      await refresh();
      reload();
      close();
      toast({ text: done });
    } catch (e) {
      toast({ text: errorText(e), tone: "error" });
    } finally {
      setBusy(false);
    }
  }

  if (error) return <Alert title="Could not load the bins">{errorText(error)}</Alert>;
  if (!list) return <PageSkeleton label="Loading the bins…" />;

  const columns: Column<Row>[] = [
    { id: "name", header: "Bin", text: (r) => r.bin.name, sort: (a, b) => a.bin.name.localeCompare(b.bin.name),
      cell: (r) => <span className="font-medium">{r.bin.name}{r.mine && <Badge tone="accent" className="ml-2">Mine</Badge>}</span> },
    { id: "type", header: "Type", text: (r) => r.bin.site, sort: (a, b) => a.bin.site.localeCompare(b.bin.site), cell: (r) => <span className="text-muted">{r.bin.site}</span> },
    { id: "camera", header: "Camera", text: (r) => r.bin.camera_id ?? "", cell: (r) => <span className="mono">{r.bin.camera_id ?? "–"}</span> },
    { id: "checks", header: "Checks", numeric: true, sort: (a, b) => a.checks - b.checks, cell: (r) => fmt(r.checks, 0) },
    { id: "rate", header: "Contamination rate", numeric: true, sort: (a, b) => (a.rate ?? -1) - (b.rate ?? -1), cell: (r) => (r.rate === null ? <span className="font-sans text-muted">Not measured yet</span> : `${fmt(r.rate)}%`) },
    { id: "actions", header: "Actions", hideOnCard: false, cell: (r) => r.mine ? (
      <span className="inline-flex gap-1">
        <Button variant="ghost" size="sm" aria-label={`Rename ${r.bin.name}`} onClick={(e) => { e.stopPropagation(); setName(r.bin.name); setRenaming(r.bin); }}><Pencil className="size-4" aria-hidden />Rename</Button>
        <Button variant="ghost" size="sm" aria-label={`Delete ${r.bin.name}`} onClick={(e) => { e.stopPropagation(); setDeleting(r.bin); }}><Trash2 className="size-4" aria-hidden />Delete</Button>
      </span>
    ) : <span className="text-xs text-muted">Built in</span> },
  ];

  return (
    <>
      <PageHeader eyebrow="Setup" title="Bins" lead="Every bin you can check. The built-in bin types are fixed; bins you add yourself can be renamed or deleted. Deleting a bin keeps its past checks.">
        <Button data-testid="add-bin" onClick={() => setAdding(true)}><Plus className="size-4" aria-hidden />Add your own bin</Button>
      </PageHeader>
      <DataTable caption="All bins" rows={rows} columns={columns} rowKey={(r) => r.bin.id} rowTestId="bin-row" pageSize={20} searchable searchLabel="Search bins" />
      <p className="mt-3 text-xs text-muted">Contamination rate = share of finished checks that were Contaminated, from {list.items.length} recent checks.</p>

      <AddBinDialog open={adding} onOpenChange={setAdding} onAdded={() => reload()} />

      <Dialog open={!!renaming} onOpenChange={(o) => !o && setRenaming(null)}>
        <DialogContent title="Rename bin">
          <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); if (renaming && name.trim()) void run(() => backend.renameBin(renaming.id, name.trim()), "Bin renamed.", () => setRenaming(null)); }}>
            <div><Label htmlFor="rename-bin">Name</Label><Input id="rename-bin" maxLength={80} required value={name} onChange={(e) => setName(e.target.value)} /></div>
            <div className="flex gap-2"><Button type="submit" loading={busy}>Save</Button><Button type="button" variant="ghost" onClick={() => setRenaming(null)}>Cancel</Button></div>
          </form>
        </DialogContent>
      </Dialog>

      <Dialog open={!!deleting} onOpenChange={(o) => !o && setDeleting(null)}>
        <DialogContent title="Delete this bin?">
          <p className="text-sm text-muted">“{deleting?.name}” will be removed. Its past checks stay in History, shown without a bin.</p>
          <div className="mt-4 flex gap-2">
            <Button variant="destructive" loading={busy} data-testid="confirm-delete-bin" onClick={() => deleting && void run(() => backend.removeBin(deleting.id), "Bin deleted.", () => setDeleting(null))}>Delete bin</Button>
            <Button variant="ghost" onClick={() => setDeleting(null)}>Cancel</Button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
