import { ArrowRight } from "lucide-react";
import { PageHeader } from "../components/Layout";
import { Card } from "../components/ui/card";
import { fmt, useLoad } from "../helpers";
import { backend } from "../lib/backend";

const NODES = ["Photo", "Resize 1152×648", "Mask2Former", "Pixel classes", "Items + rule", "Review queue"];

function Pipeline() {
  return (
    <ol aria-label="Pipeline" className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center sm:gap-1">
      {NODES.map((n, i) => (
        <li key={n} className="flex flex-col items-center gap-1 sm:flex-1 sm:flex-row sm:gap-1">
          <span className="flex min-h-12 w-full flex-1 items-center justify-center rounded-[var(--radius-control)] border border-line bg-surface-2 px-2 text-center text-sm font-semibold">{n}</span>
          {i < NODES.length - 1 && <ArrowRight aria-hidden className="size-4 shrink-0 rotate-90 text-accent-text sm:rotate-0" />}
        </li>
      ))}
    </ol>
  );
}

export function HowItWorksPage() {
  const { data: m } = useLoad(() => backend.model());
  const t = m?.active.locked_test;
  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Under the hood" title="How it works" lead="A short tour of what runs behind the page, for anyone who wants to know." />
      <Card aria-labelledby="p-h" className="space-y-2">
        <h2 id="p-h">The problem</h2>
        <p>Plastic, foil and wrappers in organic waste contaminate compost and biogas feedstock. Spotting them by eye at the bin is slow and inconsistent. EcoSort AI looks at a photo of an open bin and says where the non-organic items are.</p>
      </Card>
      <Card aria-labelledby="pipe-h">
        <h2 id="pipe-h" className="mb-3">The pipeline</h2>
        <Pipeline />
        <p className="mt-3 text-sm text-muted">The model colours every pixel as background, organic or non-organic. Connected non-organic pixels become boxed items, and a rule on their size turns that into Clean, Needs review or Contaminated. Flagged photos go to a person.</p>
      </Card>
      <Card aria-labelledby="eval-h" className="space-y-2">
        <h2 id="eval-h">How it was evaluated</h2>
        <ul className="list-disc space-y-1 pl-5">
          <li>Grouped 5-fold cross-validation, so photos of the same scene never sit on both sides of a split.</li>
          <li>A locked test set of {t ? fmt(t.photos, 0) : "67"} photos, used once and never for training or tuning.</li>
          {t && <li className="tnum">Result on the locked test: {fmt(t.mIoU_3class, 2)}% mIoU, {fmt(t.IoU_nonorg, 2)}% non-organic IoU.</li>}
          <li>The contamination rule was tuned on out-of-fold photos only, then checked once on the locked test.</li>
        </ul>
      </Card>
      <Card aria-labelledby="eng-h" className="space-y-2">
        <h2 id="eng-h">The engineering</h2>
        <ul className="list-disc space-y-1 pl-5">
          <li><b>Queue:</b> the API accepts a photo and a worker runs the model, so uploads never block.</li>
          <li><b>Review loop:</b> flagged photos wait for a person, and verdicts are stored for later training.</li>
          <li><b>Browser mode:</b> this site can run with no server. Results and history live in your browser.</li>
          <li><b>CI:</b> every push runs lint, tests, a check that the rule still reproduces, and a full stack smoke test.</li>
        </ul>
      </Card>
      <Card aria-labelledby="lim-h" className="space-y-2">
        <h2 id="lim-h">Honest limitations</h2>
        <ul className="list-disc space-y-1 pl-5">
          <li>Tested on bin photos only. Not yet tested on conveyor photos.</li>
          {m && <li className="tnum">Small non-organic items are found {m.known_weaknesses.small_non_organic_pieces_found_pct}% of the time, and {m.known_weaknesses.crowded_photos_pieces_found_pct}% in crowded photos.</li>}
          <li>The model still flags some clean bins, which is why a person reviews every flag.</li>
          {backend.kind === "browser" && <li>This live demo analyses the locked-test photos by replaying the trained model's saved answers. Your own photos need the on-device model or the server.</li>}
        </ul>
      </Card>
    </div>
  );
}
