/** Talks to the FastAPI server (Docker stack). */
import { newBinId } from "./binId";
import type { Backend, Bin, Check, CheckList, ListFilter, ModelInfo, Sample, Stats, Verdict } from "./types";

export class ApiBackend implements Backend {
  readonly kind = "server" as const;

  constructor(private base: string) {}

  private headers(): Record<string, string> {
    try {
      const key = localStorage.getItem("ecosort-api-key");
      return key ? { "X-API-Key": key } : {};
    } catch {
      return {};
    }
  }

  private async call<T>(path: string, init: RequestInit = {}): Promise<T> {
    const res = await fetch(this.base + path, { ...init, headers: { ...(init.headers as object), ...this.headers() } });
    if (!res.ok) {
      let message = `${res.status} ${res.statusText}`;
      try {
        const body = await res.json();
        message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      } catch {
        /* not JSON */
      }
      throw new Error(message);
    }
    return res.json() as Promise<T>;
  }

  private withLinks(c: Check): Check {
    const links: Check["links"] = {};
    for (const [k, v] of Object.entries(c.links || {})) links[k as keyof Check["links"]] = this.base + v;
    return { ...c, links };
  }

  private list_(path: string) {
    return this.call<CheckList>(path).then((l) => ({ ...l, items: l.items.map((c) => this.withLinks(c)) }));
  }

  bins() {
    return this.call<Bin[]>("/v1/bins");
  }
  addBin({ name, site }: { name: string; site: string }) {
    return this.call<Bin>("/v1/bins", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: newBinId(name), name, site, kind: "organic", camera_id: null }),
    });
  }
  renameBin(id: string, name: string) {
    return this.call<Bin>(`/v1/bins/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) });
  }
  async removeBin(id: string) {
    const res = await fetch(`${this.base}/v1/bins/${id}`, { method: "DELETE", headers: this.headers() });
    if (!res.ok) throw new Error(res.status === 403 ? "The built-in bins cannot be deleted." : `${res.status} ${res.statusText}`);
  }
  samples() {
    return this.call<Sample[]>("/v1/demo/samples").catch(() => [] as Sample[]);
  }
  samplePhotoUrl(id: string) {
    return `${this.base}/v1/demo/samples/${id}.jpg`;
  }
  async submit(photo: Blob, binId: string | null, source: "upload" | "camera") {
    const form = new FormData();
    form.append("file", photo, "bin.jpg");
    if (binId) form.append("bin_id", binId);
    form.append("source", source);
    return this.withLinks(await this.call<Check>("/v1/checks", { method: "POST", body: form }));
  }
  async get(id: string) {
    return this.withLinks(await this.call<Check>(`/v1/checks/${id}`));
  }
  list(filter: ListFilter = {}) {
    const q = new URLSearchParams({ limit: String(filter.limit ?? 100) });
    if (filter.decision) q.set("decision", filter.decision);
    return this.list_(`/v1/checks?${q}`);
  }
  reviewQueue() {
    return this.list_("/v1/review-queue?limit=100");
  }
  async review(id: string, verdict: Verdict) {
    return this.withLinks(
      await this.call<Check>(`/v1/checks/${id}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verdict, reviewer: "web" }),
      }),
    );
  }
  stats() {
    return this.call<Stats>("/v1/stats");
  }
  model() {
    return this.call<ModelInfo>("/v1/model");
  }
}
