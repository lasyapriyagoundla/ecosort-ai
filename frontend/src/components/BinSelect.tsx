import { Plus } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useBins, useRefreshBins } from "../bins-context";
import { backend } from "../lib/backend";
import { DEFAULT_BINS } from "../lib/localBackend";
import { errorText } from "../helpers";
import { Button } from "./ui/button";
import { Combobox, type ComboGroup } from "./ui/combobox";
import { Dialog, DialogContent } from "./ui/dialog";
import { Input, Label, Select } from "./ui/input";

const GROUPS = [...new Set(DEFAULT_BINS.map((b) => b.site))];
const DEFAULT_IDS = new Set(DEFAULT_BINS.map((b) => b.id));
const LAST_KEY = "ecosort-last-bin";

export const rememberBin = (id: string) => {
  try {
    localStorage.setItem(LAST_KEY, id);
  } catch {
    /* private mode */
  }
};
export const lastBin = () => {
  try {
    return localStorage.getItem(LAST_KEY) ?? "";
  } catch {
    return "";
  }
};

export function AddBinDialog({ open, onOpenChange, onAdded }: { open: boolean; onOpenChange: (o: boolean) => void; onAdded: (id: string) => void }) {
  const refreshBins = useRefreshBins();
  const [name, setName] = useState("");
  const [type, setType] = useState(DEFAULT_BINS[0].id);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    const clean = name.trim();
    if (!clean) return setError("Enter a name for the bin.");
    setSaving(true);
    try {
      const bin = await backend.addBin({ name: clean, site: DEFAULT_BINS.find((b) => b.id === type)!.site });
      await refreshBins();
      onAdded(bin.id);
      setName("");
      setError(null);
      onOpenChange(false);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSaving(false);
    }
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Add your own bin">
        <form onSubmit={(e) => void save(e)} className="space-y-4">
          <div><Label htmlFor="new-bin-name">Name</Label><Input id="new-bin-name" maxLength={80} required value={name} placeholder="e.g. Block C – 2nd floor" onChange={(e) => setName(e.target.value)} /></div>
          <div><Label htmlFor="new-bin-type">Type</Label>
            <Select id="new-bin-type" value={type} onChange={(e) => setType(e.target.value)}>{DEFAULT_BINS.map((b) => <option key={b.id} value={b.id}>{b.name}</option>)}</Select></div>
          {error && <p role="alert" className="text-sm text-[var(--bad-fg)]">{error}</p>}
          <div className="flex gap-2"><Button type="submit" loading={saving}>Save bin</Button><Button type="button" variant="ghost" onClick={() => onOpenChange(false)}>Cancel</Button></div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

export function BinSelect({ value, onChange }: { value: string; onChange: (id: string) => void }) {
  const bins = useBins();
  const [adding, setAdding] = useState(false);
  const mine = bins.filter((b) => !DEFAULT_IDS.has(b.id));
  const groups = useMemo<ComboGroup[]>(() => [
    ...(mine.length ? [{ heading: "My bins", items: mine.map((b) => ({ value: b.id, label: b.name })) }] : []),
    ...GROUPS.map((g) => ({ heading: g, items: DEFAULT_BINS.filter((d) => d.site === g).map((d) => ({ value: d.id, label: d.name })) })),
  ], [mine]);

  // Restore the last-used bin once the list has loaded.
  useEffect(() => {
    const last = lastBin();
    if (!value && last && bins.some((b) => b.id === last)) onChange(last);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bins]);

  const set = (id: string) => (onChange(id), rememberBin(id));
  return (
    <div>
      <Label htmlFor="bin">Bin</Label>
      <Combobox id="bin" value={value} onChange={set} groups={groups} placeholder="Choose a bin" emptyLabel="No specific bin"
        footer={(close) => (
          <button type="button" onClick={() => (close(), setAdding(true))} className="flex min-h-10 w-full items-center gap-2 rounded-[8px] px-3 text-sm font-medium hover:bg-surface-2">
            <Plus className="size-4" aria-hidden />Add your own bin…
          </button>
        )} />
      <AddBinDialog open={adding} onOpenChange={setAdding} onAdded={set} />
    </div>
  );
}
