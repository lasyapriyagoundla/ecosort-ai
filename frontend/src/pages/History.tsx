import { Download, History as HistoryIcon } from "lucide-react";
import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { csvCell, dayKey } from "../analytics";
import { useBins } from "../bins-context";
import { isDemo, useDemoIds } from "../demo";
import { PageHeader } from "../components/Layout";
import { Badge, DecisionBadge } from "../components/ui/badge";
import { Button, ButtonLink } from "../components/ui/button";
import { DataTable, type Column } from "../components/ui/data-table";
import { Alert, EmptyState } from "../components/ui/feedback";
import { Input, Label, Select } from "../components/ui/input";
import { PageSkeleton } from "../components/ui/skeleton";
import { binName, errorText, fmt, LABEL, useLoad, when } from "../helpers";
import { backend } from "../lib/backend";
import type { Check } from "../lib/types";

interface Filters { result: string; bin: string; source: string; reviewed: string; from: string; to: string }
const NONE: Filters = { result: "", bin: "", source: "", reviewed: "", from: "", to: "" };

export function HistoryPage() {
  const bins = useBins();
  const navigate = useNavigate();
  useDemoIds();
  const { data, error } = useLoad(() => backend.list({ limit: 200 }));
  const [f, setF] = useState<Filters>(NONE);
  const set = (k: keyof Filters) => (e: { target: { value: string } }) => setF((s) => ({ ...s, [k]: e.target.value }));

  const rows = useMemo(() => (data?.items ?? []).filter((c) => {
    const day = dayKey(c.created_at);
    return (!f.result || (f.result === "failed" ? c.status === "failed" : c.decision === f.result))
      && (!f.bin || (f.bin === "none" ? !c.bin_id : c.bin_id === f.bin))
      && (!f.source || c.source === f.source)
      && (!f.reviewed || (f.reviewed === "yes" ? !!c.review : !c.review))
      && (!f.from || day >= f.from) && (!f.to || day <= f.to);
  }), [data, f]);

  if (error) return <Alert title="Could not load the history">{errorText(error)}</Alert>;
  if (!data) return <PageSkeleton label="Loading the history…" />;
  if (data.items.length === 0) {
    return (
      <>
        <PageHeader eyebrow="Records" title="History" lead="Every photo you have checked." />
        <EmptyState icon={HistoryIcon} title="No checks yet" action={<ButtonLink to="/check">Check a bin</ButtonLink>}>Photos you check will be listed here, with their result and any review.</EmptyState>
      </>
    );
  }

  const active = Object.values(f).some(Boolean);
  const columns: Column<Check>[] = [
    { id: "photo", header: "Photo", cell: (c) => c.links.overlay ? <img src={c.links.overlay} alt="" width={80} height={45} loading="lazy" className="h-[45px] w-20 rounded-md bg-surface-2 object-cover" /> : null },
    { id: "when", header: "Taken", text: (c) => when(c.created_at), sort: (a, b) => a.created_at.localeCompare(b.created_at),
      cell: (c) => <span className="whitespace-nowrap">{when(c.created_at)}{isDemo(c.id) && <Badge tone="accent" className="ml-2">Demo data</Badge>}</span> },
    { id: "result", header: "Result", text: (c) => LABEL[c.decision ?? c.status], sort: (a, b) => (a.decision ?? a.status).localeCompare(b.decision ?? b.status), cell: (c) => <DecisionBadge value={c.decision ?? c.status} /> },
    { id: "bin", header: "Bin", text: (c) => binName(bins, c.bin_id), sort: (a, b) => binName(bins, a.bin_id).localeCompare(binName(bins, b.bin_id)), cell: (c) => binName(bins, c.bin_id) },
    { id: "source", header: "Source", text: (c) => c.source, cell: (c) => (c.source === "camera" ? "Camera" : "Upload") },
    { id: "items", header: "Items", numeric: true, sort: (a, b) => (a.pieces_total ?? -1) - (b.pieces_total ?? -1), cell: (c) => fmt(c.pieces_total, 0) },
    { id: "review", header: "Review", text: (c) => (c.review ? c.review.verdict : "not reviewed"), cell: (c) => (c.review ? (c.review.verdict === "confirmed" ? "Confirmed" : c.review.verdict === "false_alarm" ? "False alarm" : "Missed") : <span className="text-muted">Not reviewed</span>) },
  ];

  function exportCsv() {
    const head = ["id", "taken", "result", "bin", "source", "items", "non_organic_pct", "review", "demo"];
    const lines = rows.map((c) => [c.id, c.created_at, c.decision ?? c.status, binName(bins, c.bin_id), c.source, c.pieces_total, c.non_organic_pct, c.review?.verdict ?? "", isDemo(c.id) ? "yes" : ""].map(csvCell).join(","));
    const url = URL.createObjectURL(new Blob([[head.join(","), ...lines].join("\n") + "\n"], { type: "text/csv" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: `ecosort-history-${dayKey(new Date().toISOString())}.csv` });
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <>
      <PageHeader eyebrow="Records" title="History" lead={`The ${data.items.length} most recent checks. Click a row to open its result.`}>
        <Button variant="secondary" data-testid="export-csv" disabled={rows.length === 0} onClick={exportCsv}><Download className="size-4" aria-hidden />Export CSV ({rows.length})</Button>
      </PageHeader>
      <div className="mb-4 grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6" role="group" aria-label="Filters">
        <div><Label htmlFor="f-result">Result</Label>
          <Select id="f-result" value={f.result} onChange={set("result")}><option value="">All results</option>{(["contaminated", "needs_review", "clean"] as const).map((d) => <option key={d} value={d}>{LABEL[d]}</option>)}<option value="failed">Failed</option></Select></div>
        <div><Label htmlFor="f-bin">Bin</Label>
          <Select id="f-bin" value={f.bin} onChange={set("bin")}><option value="">All bins</option><option value="none">No bin</option>{bins.map((b) => <option key={b.id} value={b.id}>{b.name}</option>)}</Select></div>
        <div><Label htmlFor="f-source">Source</Label>
          <Select id="f-source" value={f.source} onChange={set("source")}><option value="">All sources</option><option value="upload">Upload</option><option value="camera">Camera</option></Select></div>
        <div><Label htmlFor="f-reviewed">Reviewed</Label>
          <Select id="f-reviewed" value={f.reviewed} onChange={set("reviewed")}><option value="">Any</option><option value="yes">Reviewed</option><option value="no">Not reviewed</option></Select></div>
        <div><Label htmlFor="f-from">From</Label><Input id="f-from" type="date" value={f.from} max={f.to || undefined} onChange={set("from")} /></div>
        <div><Label htmlFor="f-to">To</Label><Input id="f-to" type="date" value={f.to} min={f.from || undefined} onChange={set("to")} /></div>
      </div>
      {active && <p className="mb-3 text-sm text-muted"><span className="tnum" data-testid="filter-count">{rows.length} of {data.items.length}</span> checks match. <button type="button" className="font-medium text-accent-text underline underline-offset-4" onClick={() => setF(NONE)}>Clear filters</button></p>}
      <DataTable caption="Checks" rows={rows} columns={columns} rowKey={(c) => c.id} rowTestId="history-row" pageSize={15} searchable searchLabel="Search checks"
        onRowClick={(c) => navigate(`/check/${c.id}`)}
        empty={<EmptyState title="No checks match these filters" action={<Button variant="secondary" onClick={() => setF(NONE)}>Clear filters</Button>} />} />
    </>
  );
}
