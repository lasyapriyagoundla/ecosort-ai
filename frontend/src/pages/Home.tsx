import { ArrowRight, Camera, Cpu, Home as HomeIcon, ListChecks, Building2, UtensilsCrossed, Factory, UserCheck, ExternalLink } from "lucide-react";
import { ImageCompare } from "../components/ImageCompare";
import { SampleGallery } from "../components/SampleGallery";
import { StepProgress } from "../components/StepProgress";
import { Button, ButtonLink } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { Alert } from "../components/ui/feedback";
import { Skeleton } from "../components/ui/skeleton";
import { useAnalyse } from "../hooks/useAnalyse";
import { fmt, LABEL, useLoad } from "../helpers";
import { backend } from "../lib/backend";
import { overlayUrl, samplePhotoBlob, staticPhoto, useSampleCards, type SampleCard } from "../samples";

const HERO_ID = "locked-061";
const REPO_URL = import.meta.env.VITE_REPO_URL as string | undefined;

const STEPS = [
  { icon: Camera, title: "Photo", text: "Take a photo of the open bin with a phone, or let a fixed camera do it." },
  { icon: Cpu, title: "Model", text: "Mask2Former labels every pixel as background, organic or non-organic." },
  { icon: ListChecks, title: "Items and decision", text: "Each non-organic item is boxed and marked for pick-up. The bin is Clean, Needs review or Contaminated." },
  { icon: UserCheck, title: "Human review", text: "Flagged photos wait for a person. Their verdicts become training data." },
];
const AUDIENCE = [
  { icon: HomeIcon, title: "Households", text: "Know the kitchen bin is safe for the home composter before you add it." },
  { icon: Building2, title: "Hostels and cafeterias", text: "Catch wrappers and foil before a full bin is collected." },
  { icon: UtensilsCrossed, title: "Restaurants and events", text: "Spot a contaminated catering load while it can still be fixed." },
  { icon: Factory, title: "Compost and biogas plants", text: "Screen incoming loads and send the doubtful ones to a reviewer." },
];

function Hero({ cards }: { cards: SampleCard[] | null }) {
  const { data: m } = useLoad(() => backend.model());
  const hero = cards?.find((c) => c.id === HERO_ID);
  const r = hero?.result;
  const t = m?.active.locked_test;
  const counts = m?.contamination_rule.locked_test_counts;
  return (
    <section className="grid items-start gap-8 lg:grid-cols-[1.1fr_1fr] lg:gap-12" aria-labelledby="hero-h">
      <div className="order-2 lg:order-1">
        <p className="eyebrow mb-4">Computer vision · Mask2Former</p>
        <h1 id="hero-h" className="t-display max-w-[15em]">Spot plastic in organic waste before it ruins compost.</h1>
        <p className="mt-4 max-w-xl text-lg text-muted">
          Upload a photo of a bin. EcoSort AI finds every non-organic item, marks where to pick it up, and tells you if the bin is safe to compost.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <ButtonLink to="/check" size="lg">Check a bin <ArrowRight className="size-5" aria-hidden /></ButtonLink>
          <ButtonLink to="/how-it-works" variant="secondary" size="lg">How it works</ButtonLink>
        </div>
        <dl className="mt-8 grid grid-cols-2 gap-x-4 gap-y-5 border-t border-line pt-6 sm:grid-cols-3">
          {!t || !m ? [0, 1, 2].map((i) => <Skeleton key={i} className="h-14" />) : (
            <>
              <div><dd className="tnum text-2xl font-semibold">{fmt(t.mIoU_3class, 2)}%</dd><dt className="text-sm text-muted">mIoU</dt></div>
              <div><dd className="tnum text-2xl font-semibold">{fmt(t.IoU_nonorg, 2)}%</dd><dt className="text-sm text-muted">Non-organic IoU</dt></div>
              <div className="col-span-2 sm:col-span-1"><dd className="tnum whitespace-nowrap text-2xl font-semibold">{counts ? `${counts.old.clean_flagged}/${counts.clean_total} → ${counts.new.clean_flagged}/${counts.clean_total}` : "Not measured yet"}</dd><dt className="text-sm text-muted">False alarms on clean bins (old → new rule)</dt></div>
            </>
          )}
        </dl>
      </div>
      <figure className="order-1 lg:order-2">
        {r ? (
          <ImageCompare priority aspect="7 / 6" before={staticPhoto(HERO_ID)} after={overlayUrl(HERO_ID)} width={1152} height={648} autoReveal={70}
            beforeAlt="Photo of an organic-waste bin" afterAlt="The model's result: non-organic items boxed and tinted blue"
            chip={<span data-testid="hero-chip" className="inline-flex"><span className="tnum inline-flex items-center gap-2 rounded-full bg-surface px-3 py-1.5 text-sm font-medium shadow-pop"><span aria-hidden className="size-2 rounded-full " style={{ background: `var(--${r.decision === "clean" ? "clean" : r.decision === "needs_review" ? "review" : "bad"}-dot)` }} />{LABEL[r.decision]} · {r.pieces_total} {r.pieces_total === 1 ? "item" : "items"}</span></span>} />
        ) : <Skeleton className="aspect-video w-full" />}
        <figcaption className="mt-2 text-sm text-muted">Real model output on a test photo the model never saw. Drag to compare.</figcaption>
      </figure>
    </section>
  );
}

export function HomePage() {
  const cards = useSampleCards();
  const { data: m } = useLoad(() => backend.model());
  const { step, error, refused, run, busy } = useAnalyse();

  async function pick(c: SampleCard) {
    await run(await samplePhotoBlob(c.id), null);
  }
  const rule = m?.contamination_rule;
  const counts = rule?.locked_test_counts;

  return (
    <div className="space-y-20">
      <Hero cards={cards} />

      <section aria-labelledby="try-h">
        <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
          <div><h2 id="try-h">Try it in one click</h2><p className="mt-1 text-muted">Pick a test photo. The model checks it and opens the result.</p></div>
        </div>
        {cards ? <SampleGallery cards={cards} disabled={busy} onPick={(c) => void pick(c)} /> : <Skeleton className="h-64" />}
        <div className="mt-4"><StepProgress step={step} /></div>
        {(error || refused) && <div className="mt-4"><Alert title="That did not work">{error ?? refused}</Alert></div>}
      </section>

      <section aria-labelledby="how-h">
        <h2 id="how-h" className="mb-4">How it works</h2>
        <ol className="grid gap-4 md:grid-cols-4">
          {STEPS.map((s, i) => (
            <li key={s.title} className="rounded-card border border-line bg-surface p-5 shadow-xs">
              <span className="grid size-10 place-items-center rounded-[var(--radius-control)] bg-accent-soft text-accent-text"><s.icon className="size-5" aria-hidden /></span>
              <h3 className="mt-3"><span className="tnum mr-1.5 text-sm text-muted">{i + 1}</span>{s.title}</h3>
              <p className="mt-1 text-sm text-muted">{s.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="who-h">
        <h2 id="who-h" className="mb-4">Who it is for</h2>
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {AUDIENCE.map((a) => (
            <li key={a.title} className="rounded-card border border-line bg-surface p-5 shadow-xs">
              <a.icon className="size-5 text-accent-text" aria-hidden /><h3 className="mt-3">{a.title}</h3><p className="mt-1 text-sm text-muted">{a.text}</p>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="proof-h">
        <h2 id="proof-h" className="mb-4">Results you can check</h2>
        <Card className="grid gap-6 md:grid-cols-[1.2fr_1fr] md:items-center">
          <div>
            <h3>False alarms on the {counts ? counts.clean_total : "clean"} clean bins in the locked test</h3>
            {rule && counts ? (
              <figure className="mt-4 space-y-3" aria-label={`Old rule: ${counts.old.clean_flagged} of ${counts.clean_total} clean bins flagged. Tuned rule: ${counts.new.clean_flagged} of ${counts.clean_total}.`}>
                {([["Old rule", counts.old.clean_flagged, "bg-muted"], ["Tuned rule", counts.new.clean_flagged, "bg-ink"]] as const).map(([label, n, cls]) => (
                  <div key={label} className="grid grid-cols-[5.5rem_1fr_4rem] items-center gap-3 text-sm">
                    <span>{label}</span>
                    <span className="h-3 rounded-full bg-surface-2"><span className={`block h-3 rounded-full ${cls}`} style={{ width: `${(100 * n) / counts.clean_total}%` }} /></span>
                    <span className="tnum text-right">{n} of {counts.clean_total}</span>
                  </div>
                ))}
                <figcaption className="text-sm text-muted">Dirty bins caught: {counts.new.dirty_caught} of {counts.dirty_total}, unchanged. The tuned rule was chosen on out-of-fold photos, then checked once on the locked test.</figcaption>
              </figure>
            ) : m ? <p className="mt-4 text-muted">Not measured yet</p> : <Skeleton className="mt-4 h-20" />}
          </div>
          <div className="flex flex-wrap gap-3 md:justify-end">
            <ButtonLink to="/model" variant="secondary">Read the model card</ButtonLink>
            {REPO_URL && <Button asChild variant="secondary"><a href={REPO_URL} target="_blank" rel="noreferrer">GitHub <ExternalLink className="size-4" aria-hidden /></a></Button>}
          </div>
        </Card>
      </section>

      <section className="rounded-card border border-line bg-surface-2 px-6 py-12 text-center" aria-labelledby="cta-h">
        <h2 id="cta-h">Check your first bin</h2>
        <p className="mx-auto mt-2 max-w-md text-muted">It takes one photo. You get the items, where to pick them up, and a clear answer.</p>
        <div className="mt-5 flex justify-center"><ButtonLink to="/check" size="lg">Check a bin <ArrowRight className="size-5" aria-hidden /></ButtonLink></div>
        <p className="mt-3 text-xs text-muted">{LABEL.clean}, {LABEL.needs_review} or {LABEL.contaminated}. Every flag is reviewed by a person.</p>
      </section>
    </div>
  );
}
