import { ExternalLink } from "lucide-react";
import { useEffect, useState } from "react";
import { PageHeader } from "../components/Layout";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { Alert, StatTile } from "../components/ui/feedback";
import { Input } from "../components/ui/input";
import { PageSkeleton } from "../components/ui/skeleton";
import { SimpleTable, Td, Th, Tr } from "../components/ui/table";
import { errorText, fmt, useLoad } from "../helpers";
import { backend } from "../lib/backend";
import { useOnDevice } from "../hooks/useOnDevice";
import { removeOnDeviceModel, warmOnDeviceModel } from "../lib/onDevice";

const REPO_URL = import.meta.env.VITE_REPO_URL as string | undefined;
const MODES = ["accurate", "standard", "fast"] as const;
const NOT_MEASURED = "Not measured yet";
const NotMeasured = () => <span className="inline-block max-w-[5.5rem] whitespace-normal font-sans text-xs leading-4 text-muted">{NOT_MEASURED}</span>;
const measured = (v: number | string | undefined, suffix = "") => (typeof v === "number" ? `${fmt(v, 2)}${suffix}` : <NotMeasured />);

export function ModelPage() {
  const { data: m, error } = useLoad(() => backend.model());
  const od = useOnDevice();
  useEffect(() => { void warmOnDeviceModel(); }, []);
  const [key, setKey] = useState(() => {
    try {
      return localStorage.getItem("ecosort-api-key") ?? "";
    } catch {
      return "";
    }
  });
  if (error) return <Alert title="Could not load the model card">{errorText(error)}</Alert>;
  if (!m) return <PageSkeleton label="Loading the model card…" />;
  const a = m.active;
  const rule = m.contamination_rule;
  const fast = (mode: string) => m.alternatives.find((x) => x.id.endsWith(`-${mode}`));

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Computer vision · Mask2Former" title="Model card" lead={<>{a.architecture}. Serving: <b>{m.serving.backend}</b>, mode <b>{m.serving.inference_mode}</b>.</>}>
        <div className="flex flex-wrap gap-2">
          {REPO_URL && <Button asChild variant="secondary"><a href={REPO_URL} target="_blank" rel="noreferrer">Source code <ExternalLink className="size-4" aria-hidden /></a></Button>}
          {backend.kind === "server" && <Button asChild variant="secondary"><a href="/api/docs">API docs <ExternalLink className="size-4" aria-hidden /></a></Button>}
        </div>
      </PageHeader>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile value={`${fmt(a.locked_test.mIoU_3class, 2)}%`} label={`mIoU, ${a.locked_test.photos} locked-test photos`} />
        <StatTile value={`${fmt(a.locked_test.IoU_nonorg, 2)}%`} label="Non-organic IoU, locked test" />
        <StatTile value={`${fmt(a.speed_t4_ms.accurate, 0)} ms`} label="Per photo on a T4 GPU (accurate)" />
        <StatTile value={`${fmt(m.paper_tu_wien_2024.mIoU_3class, 2)}%`} label="TU Wien paper mIoU" hint="Fixed split" />
      </div>

      <section aria-labelledby="modes-h">
        <h2 id="modes-h" className="mb-3">Speed modes</h2>
        <SimpleTable caption="Speed and accuracy per inference mode" className="max-sm:[&_td]:px-2 max-sm:[&_th]:px-2 max-sm:[&_th]:text-[11px]">
          <thead><tr><Th>Mode</Th><Th numeric>Time (T4 GPU)</Th><Th numeric>mIoU</Th><Th numeric>Non-org. IoU</Th></tr></thead>
          <tbody>
            {MODES.map((mode) => {
              const alt = fast(mode);
              const own = mode === "accurate" ? a.locked_test : alt?.locked_test;
              return (
                <Tr key={mode}>
                  <Td className="font-medium capitalize">{mode}</Td>
                  <Td numeric>{typeof a.speed_t4_ms[mode] === "number" ? `${fmt(a.speed_t4_ms[mode], 1)} ms` : <NotMeasured />}</Td>
                  <Td numeric>{measured(own?.mIoU_3class, "%")}</Td>
                  <Td numeric>{measured(own?.IoU_nonorg, "%")}</Td>
                </Tr>
              );
            })}
            {m.on_device && (
              <Tr>
                <Td className="font-medium">{m.on_device.label}</Td>
                <Td numeric><NotMeasured /></Td>
                <Td numeric>{fmt(m.on_device.locked_test.mIoU_3class, 2)}%</Td>
                <Td numeric>{fmt(m.on_device.locked_test.IoU_nonorg, 2)}%</Td>
              </Tr>
            )}
          </tbody>
        </SimpleTable>
        {m.on_device && (
          <p className="mt-2 text-sm text-muted">
            {m.on_device.label}: {m.on_device.locked_test.dirty_caught} of {m.on_device.locked_test.dirty_total} dirty bins caught, {m.on_device.locked_test.clean_flagged} of {m.on_device.locked_test.clean_total} clean bins wrongly flagged, on the {m.on_device.locked_test.photos} locked-test photos. {m.on_device.note}
          </p>
        )}
      </section>

      {backend.kind === "browser" && od.status !== "unsupported" && (
        <Card aria-labelledby="dl-h" data-testid="downloaded-model">
          <h2 id="dl-h" className="mb-2">On-device model</h2>
          {od.cachedBytes !== null ? (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <p>Downloaded model: <b className="tnum">{(od.cachedBytes / 1e6).toFixed(1)} MB</b></p>
              <Button variant="secondary" size="sm" onClick={() => void removeOnDeviceModel()}>Remove</Button>
            </div>
          ) : <p className="text-muted">Not downloaded. You can download it on the Check page to analyse your own photos.</p>}
          {od.engine && <p className="mt-2 text-sm">Engine in use: <b>{od.engine === "webgpu" ? "WebGPU" : "WebAssembly"}</b>{od.engine === "wasm" && <span className="text-muted"> ({od.threads} thread{od.threads === 1 ? "" : "s"})</span>}</p>}
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card aria-labelledby="rule-h">
          <h2 id="rule-h" className="mb-3">Contamination rule: old vs new</h2>
          <SimpleTable caption="Old and new contamination rule">
            <thead><tr><Th>On the locked test</Th><Th numeric>Old</Th><Th numeric>Now</Th></tr></thead>
            <tbody>
              <Tr><Td>Flag at (non-organic px)</Td><Td numeric>{rule.old.flag_at_px}</Td><Td numeric>{rule.new.flag_at_px}</Td></Tr>
              <Tr><Td>Dirty bins caught (rate)</Td><Td numeric>{rule.old.locked_test_sensitivity}%</Td><Td numeric>{rule.new.locked_test_sensitivity}%</Td></Tr>
              {rule.locked_test_counts && <Tr><Td>Clean bins flagged</Td><Td numeric>{rule.locked_test_counts.old.clean_flagged} of {rule.locked_test_counts.clean_total}</Td><Td numeric>{rule.locked_test_counts.new.clean_flagged} of {rule.locked_test_counts.clean_total}</Td></Tr>}
              {rule.locked_test_counts && <Tr><Td>Dirty bins caught</Td><Td numeric>{rule.locked_test_counts.old.dirty_caught} of {rule.locked_test_counts.dirty_total}</Td><Td numeric>{rule.locked_test_counts.new.dirty_caught} of {rule.locked_test_counts.dirty_total}</Td></Tr>}
              <Tr><Td>Clean bins passed (rate)</Td><Td numeric>{rule.old.locked_test_specificity}%</Td><Td numeric>{rule.new.locked_test_specificity}%</Td></Tr>
            </tbody>
          </SimpleTable>
          <p className="mt-3 text-sm text-muted">{rule.how_chosen} Photos with {rule.new.clean_below_px}–{rule.new.flag_at_px - 1} px go to a reviewer.</p>
        </Card>
        <Card aria-labelledby="weak-h">
          <h2 id="weak-h" className="mb-3">Known weaknesses</h2>
          <ul className="space-y-1">
            <li>Small non-organic items found: <b className="tnum">{m.known_weaknesses.small_non_organic_pieces_found_pct}%</b></li>
            <li>Items found in crowded photos: <b className="tnum">{m.known_weaknesses.crowded_photos_pieces_found_pct}%</b></li>
          </ul>
          <p className="mt-2 text-sm text-muted">{m.known_weaknesses.note}</p>
          <p className="mt-2 text-sm"><b>Domain shift:</b> trained on one top-down bin camera. Large plastic containers, trays or bin walls in view can be read as non-organic waste. Take photos from above showing only the waste.</p>
          <h3 className="mt-4">Other versions</h3>
          <ul className="mt-1 space-y-2 text-sm">
            {m.alternatives.map((x) => (
              <li key={x.id}><b>{x.id}</b>: mIoU {typeof x.locked_test.mIoU_3class === "number" ? `${x.locked_test.mIoU_3class}%` : NOT_MEASURED.toLowerCase()}, {fmt(x.speed_t4_ms, 1)} ms. <span className="text-muted">{x.why_not_active}</span></li>
            ))}
          </ul>
        </Card>
      </div>

      {backend.kind === "server" && (
        <Card aria-labelledby="key-h">
          <h2 id="key-h">API key</h2>
          <p className="mb-3 mt-1 text-sm text-muted">Only needed when the server sets API_KEY. Kept in this browser only.</p>
          <div className="flex flex-wrap gap-2">
            <Input type="password" aria-label="API key" value={key} onChange={(e) => setKey(e.target.value)} className="max-w-xs" />
            <Button variant="secondary" onClick={() => { try { localStorage.setItem("ecosort-api-key", key.trim()); } catch { /* private mode */ } }}>Save</Button>
          </div>
        </Card>
      )}
    </div>
  );
}
