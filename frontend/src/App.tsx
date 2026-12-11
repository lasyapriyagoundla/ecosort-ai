import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { HashRouter, Route, Routes, useLocation } from "react-router-dom";
import { BinsContext, RefreshBinsContext } from "./bins-context";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { BottomTabBar, Footer, Header } from "./components/Layout";
import { PageSkeleton } from "./components/ui/skeleton";
import { ToastProvider } from "./components/ui/toast";
import { TooltipProvider } from "./components/ui/tooltip";
import { useReviewCount } from "./hooks/useReviewCount";
import { backend } from "./lib/backend";
import type { Bin } from "./lib/types";
import { HomePage } from "./pages/Home";
import { NotFoundPage } from "./pages/NotFound";

const BinsPage = lazy(() => import("./pages/Bins").then((m) => ({ default: m.BinsPage })));
const CamerasPage = lazy(() => import("./pages/Cameras").then((m) => ({ default: m.CamerasPage })));
const CheckPage = lazy(() => import("./pages/Check").then((m) => ({ default: m.CheckPage })));
const HistoryPage = lazy(() => import("./pages/History").then((m) => ({ default: m.HistoryPage })));
const HowItWorksPage = lazy(() => import("./pages/HowItWorks").then((m) => ({ default: m.HowItWorksPage })));
const ResultPage = lazy(() => import("./pages/Result").then((m) => ({ default: m.ResultPage })));
const ReviewPage = lazy(() => import("./pages/Review").then((m) => ({ default: m.ReviewPage })));
const CommandPalette = lazy(() => import("./components/CommandPalette").then((m) => ({ default: m.CommandPalette })));
const DashboardPage = lazy(() => import("./pages/Dashboard").then((m) => ({ default: m.DashboardPage })));
const ModelPage = lazy(() => import("./pages/Model").then((m) => ({ default: m.ModelPage })));
const UiGalleryPage = import.meta.env.DEV ? lazy(() => import("./pages/UiGallery").then((m) => ({ default: m.UiGalleryPage }))) : null;

const TITLES: Record<string, string> = {
  "/": "Home", "/check": "Check a bin", "/review": "Review queue", "/dashboard": "Dashboard", "/cameras": "Cameras",
  "/history": "History", "/bins": "Bins", "/model": "Model card", "/how-it-works": "How it works", "/ui": "Component gallery",
};

function Shell() {
  const { pathname, key } = useLocation();
  const [bins, setBins] = useState<Bin[]>([]);
  const [serving, setServing] = useState("");
  const [palette, setPalette] = useState(false);
  const main = useRef<HTMLElement>(null);
  const reviewCount = useReviewCount(key);
  const refreshBins = useCallback(() => backend.bins().then(setBins, () => setBins([])), []);

  useEffect(() => {
    void refreshBins();
    backend.model().then(
      (m) => setServing(backend.kind === "browser" ? "Runs in your browser" : `Server · ${m.active.id} · ${m.serving.inference_mode}`),
      () => setServing("Server not reachable"),
    );
  }, [refreshBins]);

  useEffect(() => {
    const title = pathname.startsWith("/check/") ? "Result" : TITLES[pathname] ?? "Page not found";
    document.title = pathname === "/" ? "EcoSort AI · Spot plastic in organic waste" : `${title} · EcoSort AI`;
    main.current?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [pathname]);

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPalette((p) => !p);
      }
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  return (
    <BinsContext.Provider value={bins}>
      <RefreshBinsContext.Provider value={refreshBins}>
        <a href="#main" onClick={(e) => (e.preventDefault(), main.current?.focus())}
          className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-[80] focus:rounded-[var(--radius-control)] focus:bg-ink focus:px-4 focus:py-2 focus:text-bg">Skip to content</a>
        <Header serving={serving} reviewCount={reviewCount} onSearch={() => setPalette(true)} />
        <main ref={main} id="main" tabIndex={-1} className="mx-auto min-h-[calc(100svh-3.5rem)] max-w-[1200px] px-4 py-6 md:px-6 md:py-10">
          <ErrorBoundary key={pathname}>
            <Suspense fallback={<PageSkeleton />}>
              <Routes>
                <Route path="/" element={<HomePage />} />
                <Route path="/home" element={<HomePage />} />
                <Route path="/check" element={<CheckPage />} />
                <Route path="/check/:id" element={<ResultRoute />} />
                <Route path="/review" element={<ReviewPage />} />
                <Route path="/dashboard" element={<DashboardPage />} />
                <Route path="/cameras" element={<CamerasPage />} />
                <Route path="/history" element={<HistoryPage />} />
                <Route path="/bins" element={<BinsPage />} />
                <Route path="/model" element={<ModelPage />} />
                <Route path="/how-it-works" element={<HowItWorksPage />} />
                {UiGalleryPage && <Route path="/ui" element={<UiGalleryPage />} />}
                <Route path="*" element={<NotFoundPage />} />
              </Routes>
            </Suspense>
          </ErrorBoundary>
        </main>
        <Footer />
        <BottomTabBar reviewCount={reviewCount} serving={serving} />
        {palette && <Suspense fallback={null}><CommandPalette open={palette} onOpenChange={setPalette} /></Suspense>}
      </RefreshBinsContext.Provider>
    </BinsContext.Provider>
  );
}

function ResultRoute() {
  const id = useLocation().pathname.split("/")[2];
  return <ResultPage id={id} />;
}

export function App() {
  return (
    <TooltipProvider>
      <ToastProvider>
        <HashRouter>
          <Shell />
        </HashRouter>
      </ToastProvider>
    </TooltipProvider>
  );
}
