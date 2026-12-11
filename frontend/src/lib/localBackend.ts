/**
 * Browser-only mode: no server at all. Used for the free live site (Vercel / GitHub Pages).
 * Checks, reviews and statistics live in this browser (IndexedDB). The model's answer comes from:
 *   1. replay: the trained model's saved prediction for one of the 67 locked-test photos, or
 *   2. the on-device model (onDevice.ts) for any other photo, once the user has downloaded it.
 * The post-processing and rule are the same as the server's (pipeline.ts, parity-tested).
 */
import { decodeMask, InvalidPhoto, overlayBlob, rgbaToBlob, thumbDistance, thumbnail, toModelInput } from "./images";
import { newBinId } from "./binId";
import { getOnDeviceModel, isOnDeviceEnabled } from "./onDevice";
import { drawPieces, RULE, summarize, tint } from "./pipeline";
import { openStore, type KeyValueStore } from "./store";
import type { Backend, Bin, Check, CheckList, Decision, ListFilter, ModelInfo, Sample, Stats, Verdict } from "./types";

export const DEFAULT_BINS: Bin[] = [
  { id: "household-kitchen", name: "Household kitchen bin", site: "Homes and residential", kind: "organic", camera_id: null },
  { id: "apartment-shared", name: "Apartment / society shared wet-waste bin", site: "Homes and residential", kind: "organic", camera_id: null },
  { id: "home-composter", name: "Home composter (before adding waste)", site: "Homes and residential", kind: "organic", camera_id: null },
  { id: "hostel-kitchen", name: "Hostel / dormitory kitchen", site: "Education and workplaces", kind: "organic", camera_id: "CAM-01" },
  { id: "cafeteria", name: "Cafeteria / canteen", site: "Education and workplaces", kind: "organic", camera_id: "CAM-02" },
  { id: "office-pantry", name: "Office pantry", site: "Education and workplaces", kind: "organic", camera_id: null },
  { id: "restaurant-kitchen", name: "Restaurant kitchen", site: "Food and hospitality", kind: "organic", camera_id: "CAM-03" },
  { id: "hotel-buffet", name: "Hotel / banquet buffet waste", site: "Food and hospitality", kind: "organic", camera_id: null },
  { id: "event-catering", name: "Event or wedding catering waste", site: "Food and hospitality", kind: "organic", camera_id: null },
  { id: "food-court", name: "Food court", site: "Food and hospitality", kind: "organic", camera_id: null },
  { id: "vegetable-market", name: "Fruit and vegetable market", site: "Food and hospitality", kind: "organic", camera_id: null },
  { id: "hospital-kitchen", name: "Hospital kitchen (food waste only)", site: "Institutions", kind: "organic", camera_id: null },
  { id: "community-kitchen", name: "Community / temple kitchen", site: "Institutions", kind: "organic", camera_id: null },
  { id: "street-collection", name: "Street or ward collection point", site: "City collection and processing", kind: "organic", camera_id: null },
  { id: "collection-vehicle", name: "Collection vehicle before unloading", site: "City collection and processing", kind: "organic", camera_id: null },
  { id: "compost-intake", name: "Compost plant intake", site: "City collection and processing", kind: "organic", camera_id: "CAM-04" },
  { id: "biogas-intake", name: "Biogas plant intake", site: "City collection and processing", kind: "organic", camera_id: null },
];
const MAX_THUMB_DISTANCE = 0.35; // same as the server's replay matcher
const FLAGGED: Decision[] = ["contaminated", "needs_review"];

interface SampleRecord extends Sample {
  photo: string;
  mask: string;
  non_organic_p995: number | null;
}

const asset = (path: string) => `${import.meta.env.BASE_URL}${path}`;
const newId = () => crypto.randomUUID().replace(/-/g, "");
const now = () => new Date().toISOString();

export class LocalBackend implements Backend {
  readonly kind = "browser" as const;
  private store: Promise<KeyValueStore> = openStore();
  private manifest: Promise<{ model_version: string; samples: SampleRecord[] }> | null = null;
  private thumbs: Promise<Float32Array[]> | null = null;
  private urls = new Map<string, string>();

  private loadManifest() {
    this.manifest ??= fetch(asset("samples/manifest.json")).then((r) => r.json());
    return this.manifest;
  }

  private loadThumbs() {
    this.thumbs ??= this.loadManifest().then((m) =>
      Promise.all(
        m.samples.map(async (s) => {
          const blob = await (await fetch(asset(`samples/${s.photo}`))).blob();
          return thumbnail((await toModelInput(blob)).rgba);
        }),
      ),
    );
    return this.thumbs;
  }

  private async withLinks(c: Check): Promise<Check> {
    if (c.status !== "done") return { ...c, links: {} };
    const store = await this.store;
    const links: Check["links"] = {};
    for (const name of ["photo", "overlay"] as const) {
      const key = `${c.id}/${name}`;
      if (!this.urls.has(key)) {
        const blob = await store.get<Blob>("files", key);
        if (blob) this.urls.set(key, URL.createObjectURL(blob));
      }
      links[name] = this.urls.get(key);
    }
    return { ...c, links };
  }

  private async save(c: Check) {
    const { links: _links, ...plain } = c;
    await (await this.store).put("checks", c.id, plain);
  }

  private async allChecks(): Promise<Check[]> {
    const rows = await (await this.store).all<Check>("checks");
    return rows.sort((a, b) => b.created_at.localeCompare(a.created_at));
  }

  async bins() {
    const mine = (await (await this.store).all<Bin>("bins")).sort((a, b) => a.name.localeCompare(b.name));
    return [...DEFAULT_BINS, ...mine];
  }

  async addBin({ name, site }: { name: string; site: string }): Promise<Bin> {
    const bin: Bin = { id: newBinId(name), name, site, kind: "organic", camera_id: null };
    await (await this.store).put("bins", bin.id, bin);
    return bin;
  }

  async renameBin(id: string, name: string): Promise<Bin> {
    const store = await this.store;
    const bin = await store.get<Bin>("bins", id);
    if (!bin) throw new Error("Only bins you added can be renamed.");
    const next = { ...bin, name };
    await store.put("bins", id, next);
    return next;
  }

  async removeBin(id: string): Promise<void> {
    const store = await this.store;
    if (!(await store.get<Bin>("bins", id))) throw new Error("Only bins you added can be deleted.");
    await store.delete("bins", id);
    for (const c of await this.allChecks()) if (c.bin_id === id) await this.save({ ...c, bin_id: null });
  }

  async backdate(id: string, iso: string): Promise<void> {
    const c = await (await this.store).get<Check>("checks", id);
    if (!c) return;
    const shift = Date.parse(iso) - Date.parse(c.created_at);
    await this.save({ ...c, created_at: iso, finished_at: c.finished_at ? new Date(Date.parse(c.finished_at) + shift).toISOString() : null,
      review: c.review ? { ...c.review, created_at: new Date(Date.parse(c.review.created_at) + shift).toISOString() } : null });
  }

  async removeChecks(ids: string[]): Promise<void> {
    const store = await this.store;
    for (const id of ids) {
      await store.delete("checks", id);
      for (const name of ["photo", "overlay"]) {
        await store.delete("files", `${id}/${name}`);
        const url = this.urls.get(`${id}/${name}`);
        if (url) URL.revokeObjectURL(url);
        this.urls.delete(`${id}/${name}`);
      }
    }
  }

  async samples(): Promise<Sample[]> {
    const m = await this.loadManifest();
    return m.samples.map(({ id, image_id, img_type, truth_has_non_organic }) => ({ id, image_id, img_type, truth_has_non_organic }));
  }

  samplePhotoUrl(id: string) {
    return asset(`samples/${id}.jpg`);
  }

  async submit(photo: Blob, binId: string | null, source: "upload" | "camera"): Promise<Check> {
    const check: Check = {
      id: newId(), bin_id: binId, source, status: "queued", error: null, created_at: now(), finished_at: null,
      decision: null, advice: null, non_organic_px: null, non_organic_pct: null, organic_pct: null, pieces_total: null,
      non_organic_p995: null, aspect_warning: false, model_version: null, inference_mode: null, rule_version: null,
      total_ms: null, result: null, review: null, links: {},
    };
    await this.save(check);
    void this.process(check, photo); // like the queue worker: the caller polls get()
    return check;
  }

  private async process(check: Check, photo: Blob) {
    const t0 = performance.now();
    check.status = "running";
    await this.save(check);
    try {
      const input = await toModelInput(photo);
      const t1 = performance.now();
      // The 67 locked-test photos keep their saved accurate results (instant); any other photo uses the on-device model.
      const m = await this.loadManifest();
      const thumbs = await this.loadThumbs();
      const t = thumbnail(input.rgba);
      let best = 0;
      let bestD = Infinity;
      thumbs.forEach((th, i) => {
        const d = thumbDistance(t, th);
        if (d < bestD) [best, bestD] = [i, d];
      });
      let mask: Uint8Array;
      let p995: number | null = null;
      let modelVersion: string;
      let mode: string;
      if (bestD <= MAX_THUMB_DISTANCE) {
        mask = await decodeMask(asset(`samples/${m.samples[best].mask}`));
        p995 = m.samples[best].non_organic_p995;
        modelVersion = m.model_version;
        mode = "replay";
      } else {
        const onDevice = await getOnDeviceModel();
        if (!onDevice)
          throw new InvalidPhoto(
            "This live demo can analyse the 67 locked-test photos right away. To analyse your own photo, download the on-device model (one-time, about 274 MB).",
          );
        const pred = await onDevice.predict(input.rgba);
        ({ mask, p995 } = pred);
        modelVersion = onDevice.version;
        mode = onDevice.mode;
      }
      const t2 = performance.now();
      const result = summarize(mask, {
        p995, modelVersion, mode, originalSize: input.originalSize, aspectWarning: input.aspectWarning, timings: {},
      });
      const overlay = await overlayBlob(tint(input.rgba, mask), (ctx) => drawPieces(ctx, result.pieces));
      const store = await this.store;
      await store.put("files", `${check.id}/photo`, await rgbaToBlob(input.rgba, "image/jpeg"));
      await store.put("files", `${check.id}/overlay`, overlay);
      const t3 = performance.now();
      result.timings_ms = {
        preprocess: Math.round(t1 - t0), predict_total: Math.round(t2 - t1), postprocess: Math.round(t3 - t2), total: Math.round(t3 - t0),
      };
      Object.assign(check, {
        status: "done", finished_at: now(), decision: result.decision, advice: result.advice,
        non_organic_px: result.non_organic_px, non_organic_pct: result.shares_pct.non_organic, organic_pct: result.shares_pct.organic,
        pieces_total: result.pieces_total, non_organic_p995: p995, aspect_warning: input.aspectWarning,
        model_version: modelVersion, inference_mode: mode, rule_version: RULE.version, total_ms: result.timings_ms.total, result,
      });
    } catch (err) {
      check.status = "failed";
      check.error = err instanceof InvalidPhoto ? err.message : "Something went wrong while analysing the photo.";
      check.finished_at = now();
      if (!(err instanceof InvalidPhoto)) console.error(err);
    }
    await this.save(check);
  }

  async get(id: string) {
    const c = await (await this.store).get<Check>("checks", id);
    if (!c) throw new Error("Check not found.");
    return this.withLinks(c);
  }

  async list(filter: ListFilter = {}): Promise<CheckList> {
    let rows = await this.allChecks();
    if (filter.decision) rows = rows.filter((c) => c.decision === filter.decision);
    return { total: rows.length, items: await Promise.all(rows.slice(0, filter.limit ?? 100).map((c) => this.withLinks(c))) };
  }

  async reviewQueue(): Promise<CheckList> {
    const rows = (await this.allChecks())
      .filter((c) => c.status === "done" && c.decision && FLAGGED.includes(c.decision) && !c.review)
      .reverse();
    return { total: rows.length, items: await Promise.all(rows.map((c) => this.withLinks(c))) };
  }

  async review(id: string, verdict: Verdict) {
    const c = await (await this.store).get<Check>("checks", id);
    if (!c) throw new Error("Check not found.");
    if (c.status !== "done") throw new Error("Only finished checks can be reviewed.");
    c.review = { verdict, reviewer: "web", note: "", created_at: now() };
    await this.save(c);
    return this.withLinks(c);
  }

  async stats(): Promise<Stats> {
    const all = await this.allChecks();
    const done = all.filter((c) => c.status === "done");
    const by_decision = { clean: 0, needs_review: 0, contaminated: 0 } as Record<Decision, number>;
    const perBin = new Map<string, Record<Decision, number>>();
    for (const c of done) {
      by_decision[c.decision!]++;
      const key = c.bin_id ?? "none";
      if (!perBin.has(key)) perBin.set(key, { clean: 0, needs_review: 0, contaminated: 0 });
      perBin.get(key)![c.decision!]++;
    }
    const reviews = { confirmed: 0, false_alarm: 0, missed: 0 } as Record<Verdict, number>;
    for (const c of done) if (c.review) reviews[c.review.verdict]++;
    const judged = reviews.confirmed + reviews.false_alarm;
    const ms = done.map((c) => c.total_ms ?? 0).sort((a, b) => a - b);
    const median = ms.length ? (ms.length % 2 ? ms[(ms.length - 1) / 2] : (ms[ms.length / 2 - 1] + ms[ms.length / 2]) / 2) : null;
    return {
      checks_total: done.length,
      by_decision,
      by_bin: [...perBin.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([bin_id, counts]) => {
        const total = counts.clean + counts.needs_review + counts.contaminated;
        return { bin_id, ...counts, total, flag_rate_pct: Math.round((1000 * counts.contaminated) / Math.max(1, total)) / 10 };
      }),
      waiting_for_review: done.filter((c) => FLAGGED.includes(c.decision!) && !c.review).length,
      reviews,
      reviewer_confirm_rate_pct: judged ? Math.round((1000 * reviews.confirmed) / judged) / 10 : null,
      median_total_ms: median,
      failed: all.filter((c) => c.status === "failed").length,
    };
  }

  async model(): Promise<ModelInfo> {
    const registry = await (await fetch(asset("model_registry.json"))).json();
    const onDevice = await isOnDeviceEnabled();
    return {
      serving: { backend: onDevice ? "browser (on-device)" : "browser (replay)", inference_mode: onDevice ? "fast (on device)" : "replay", rule: RULE },
      ...registry,
    };
  }
}
