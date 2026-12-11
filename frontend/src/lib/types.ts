export type Decision = "clean" | "needs_review" | "contaminated";
export type Status = "queued" | "running" | "done" | "failed";
export type Verdict = "confirmed" | "false_alarm" | "missed";

export interface Bin {
  id: string;
  name: string;
  site: string;
  kind: string;
  camera_id: string | null;
}

export interface Piece {
  id: number;
  area_px: number;
  share_of_photo_pct: number;
  bbox: [number, number, number, number]; // x, y, width, height on the 1152 x 648 model input
  pick_point: [number, number];
  mean_confidence: number | null;
}

export interface Rule {
  version: string;
  clean_below_px: number;
  flag_at_px: number;
}

export interface CheckResult {
  decision: Decision;
  advice: string;
  width: number;
  height: number;
  shares_pct: { background: number; organic: number; non_organic: number };
  non_organic_px: number;
  pieces: Piece[];
  pieces_total: number;
  non_organic_p995: number | null;
  original_size: [number, number];
  aspect_warning: boolean;
  model_version: string;
  inference_mode: string;
  rule: Rule;
  timings_ms: Record<string, number>;
}

export interface Review {
  verdict: Verdict;
  reviewer: string;
  note: string;
  created_at: string;
}

/** Same shape as the API's CheckOut, so pages do not care which backend answered. */
export interface Check {
  id: string;
  bin_id: string | null;
  source: "upload" | "camera";
  status: Status;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  decision: Decision | null;
  advice: string | null;
  non_organic_px: number | null;
  non_organic_pct: number | null;
  organic_pct: number | null;
  pieces_total: number | null;
  non_organic_p995: number | null;
  aspect_warning: boolean;
  model_version: string | null;
  inference_mode: string | null;
  rule_version: string | null;
  total_ms: number | null;
  result: CheckResult | null;
  review: Review | null;
  links: { photo?: string; overlay?: string; mask?: string };
}

export interface CheckList {
  total: number;
  items: Check[];
}

export interface Stats {
  checks_total: number;
  by_decision: Record<Decision, number>;
  by_bin: Array<{ bin_id: string; clean: number; needs_review: number; contaminated: number; total: number; flag_rate_pct: number }>;
  waiting_for_review: number;
  reviews: Record<Verdict, number>;
  reviewer_confirm_rate_pct: number | null;
  median_total_ms: number | null;
  failed: number;
}

export interface Sample {
  id: string;
  image_id: string;
  img_type: string;
  truth_has_non_organic: boolean;
}

export interface ModelInfo {
  serving: { backend: string; inference_mode: string; rule: Rule };
  active: {
    id: string;
    architecture: string;
    locked_test: Record<string, number>;
    speed_t4_ms: Record<string, number>;
  };
  on_device?: { id: string; label: string; format: string; size_mb: number; note: string; locked_test: { photos: number; mIoU_3class: number; IoU_nonorg: number; dirty_caught: number; dirty_total: number; clean_flagged: number; clean_total: number } };
  alternatives: Array<{ id: string; locked_test: Record<string, number | string>; speed_t4_ms: number; why_not_active: string }>;
  paper_tu_wien_2024: { mIoU_3class: number };
  contamination_rule: {
    old: { flag_at_px: number; locked_test_sensitivity: number; locked_test_specificity: number };
    new: { clean_below_px: number; flag_at_px: number; locked_test_sensitivity: number; locked_test_specificity: number };
    how_chosen: string;
    locked_test_counts?: { clean_total: number; dirty_total: number; old: { clean_flagged: number; dirty_caught: number }; new: { clean_flagged: number; dirty_caught: number } };
  };
  known_weaknesses: { small_non_organic_pieces_found_pct: number; crowded_photos_pieces_found_pct: number; note: string };
}

export interface ListFilter {
  decision?: Decision;
  limit?: number;
}

/** Everything the pages need. Two implementations: the FastAPI server, or the browser itself. */
export interface Backend {
  readonly kind: "server" | "browser";
  bins(): Promise<Bin[]>;
  addBin(input: { name: string; site: string }): Promise<Bin>;
  renameBin(id: string, name: string): Promise<Bin>;
  removeBin(id: string): Promise<void>;
  /** Browser mode only: the server keeps its history. Used to clear demo data. */
  removeChecks?(ids: string[]): Promise<void>;
  /** Browser mode only: move a check back in time. Used so demo data covers several days. */
  backdate?(id: string, iso: string): Promise<void>;
  samples(): Promise<Sample[]>;
  samplePhotoUrl(id: string): string;
  submit(photo: Blob, binId: string | null, source: "upload" | "camera"): Promise<Check>;
  get(id: string): Promise<Check>;
  list(filter?: ListFilter): Promise<CheckList>;
  reviewQueue(): Promise<CheckList>;
  review(id: string, verdict: Verdict): Promise<Check>;
  stats(): Promise<Stats>;
  model(): Promise<ModelInfo>;
}
