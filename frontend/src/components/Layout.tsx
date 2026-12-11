import { BarChart3, Cpu, History, Home, Info, LayoutGrid, Menu, Monitor, Moon, ClipboardCheck, ScanSearch, Search, Sun, Video, BookOpen, Check, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { backend } from "../lib/backend";
import { useTheme, type ThemePref } from "../hooks/useTheme";
import { cn } from "../utils";
import { Badge } from "./ui/badge";
import { Logo } from "./Logo";
import { Button } from "./ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuTrigger } from "./ui/dropdown";
import { Kbd } from "./ui/extras";
import { Sheet, SheetClose, SheetContent } from "./ui/sheet";
import { Tooltip } from "./ui/tooltip";

const REPO_URL = import.meta.env.VITE_REPO_URL as string | undefined;

interface NavItem { to: string; label: string; icon: LucideIcon }
export const MAIN_NAV: NavItem[] = [
  { to: "/", label: "Home", icon: Home }, { to: "/check", label: "Check", icon: ScanSearch },
  { to: "/review", label: "Review", icon: ClipboardCheck }, { to: "/dashboard", label: "Dashboard", icon: BarChart3 },
];
export const MORE_NAV: NavItem[] = [
  { to: "/cameras", label: "Cameras", icon: Video }, { to: "/history", label: "History", icon: History },
  { to: "/bins", label: "Bins", icon: LayoutGrid }, { to: "/model", label: "Model card", icon: Cpu },
  { to: "/how-it-works", label: "How it works", icon: Info },
];

const THEMES: Array<[ThemePref, string, LucideIcon]> = [["light", "Light", Sun], ["dark", "Dark", Moon], ["system", "System", Monitor]];
export function ThemeMenu() {
  const { pref, choose } = useTheme();
  const Icon = THEMES.find(([p]) => p === pref)![2];
  return (
    <DropdownMenu>
      <Tooltip label="Theme">
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="icon" aria-label="Theme" data-testid="theme-toggle"><Icon className="size-5" aria-hidden /></Button>
        </DropdownMenuTrigger>
      </Tooltip>
      <DropdownMenuContent>
        <DropdownMenuLabel>Theme</DropdownMenuLabel>
        {THEMES.map(([p, label, I]) => (
          <DropdownMenuItem key={p} data-testid={`theme-${p}`} onSelect={() => choose(p)}>
            <I className="size-4 text-muted" aria-hidden />{label}{pref === p && <Check className="ml-auto size-4 text-accent-text" aria-hidden />}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

const navCls = ({ isActive }: { isActive: boolean }) =>
  cn("relative inline-flex min-h-11 items-center gap-1.5 rounded-[var(--radius-control)] px-3 text-sm font-medium transition-colors duration-150 hover:text-ink",
    isActive ? "text-ink after:absolute after:inset-x-3 after:-bottom-[9px] after:h-0.5 after:rounded-full after:bg-accent" : "text-muted");

export function Header({ serving, reviewCount, onSearch }: { serving: string; reviewCount: number; onSearch: () => void }) {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-surface/90 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1200px] items-center gap-2 px-4 md:px-6">
        <Logo size="sm" />
        <nav aria-label="Main" className="ml-4 hidden items-center gap-0.5 lg:flex">
          {MAIN_NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.to === "/"} className={navCls}>
              {n.label}{n.to === "/review" && reviewCount > 0 && <Badge tone="accent" className="tnum px-1.5" ><span aria-hidden data-testid="review-count">{reviewCount}</span><span className="sr-only">{reviewCount} waiting</span></Badge>}
            </NavLink>
          ))}
          <DropdownMenu>
            <DropdownMenuTrigger asChild><Button variant="ghost" size="sm" className="min-h-11 text-muted">More</Button></DropdownMenuTrigger>
            <DropdownMenuContent align="start">
              {MORE_NAV.map((n) => (
                <DropdownMenuItem key={n.to} asChild><Link to={n.to}><n.icon className="size-4 text-muted" aria-hidden />{n.label}</Link></DropdownMenuItem>
              ))}
              {backend.kind === "server" && <DropdownMenuItem asChild><a href="/api/docs"><BookOpen className="size-4 text-muted" aria-hidden />API docs</a></DropdownMenuItem>}
            </DropdownMenuContent>
          </DropdownMenu>
        </nav>
        <div className="ml-auto flex items-center gap-1">
          {serving && <span className="mr-1 hidden max-w-[16rem] truncate rounded-full border border-line bg-surface-2 px-3 py-1 text-xs font-medium text-muted md:inline" data-testid="serving-badge">{serving}</span>}
          <Button variant="secondary" size="sm" className="hidden min-h-9 gap-2 text-muted md:inline-flex" onClick={onSearch} data-testid="open-palette">
            <Search className="size-4" aria-hidden />Search<Kbd>Ctrl K</Kbd>
          </Button>
          <Button variant="ghost" size="icon" className="md:hidden" aria-label="Search and jump to" onClick={onSearch}><Search className="size-5" aria-hidden /></Button>
          <ThemeMenu />
        </div>
      </div>
    </header>
  );
}

export function BottomTabBar({ reviewCount, serving }: { reviewCount: number; serving: string }) {
  const [more, setMore] = useState(false);
  const tab = ({ isActive }: { isActive: boolean }) =>
    cn("relative flex min-h-14 flex-col items-center justify-center gap-0.5 text-xs font-medium", isActive ? "text-accent-text" : "text-muted");
  return (
    <nav aria-label="Quick" className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-line bg-surface/95 pb-[env(safe-area-inset-bottom)] backdrop-blur lg:hidden">
      {MAIN_NAV.map((n) => (
        <NavLink key={n.to} to={n.to} end={n.to === "/"} className={tab}>
          <span className="relative"><n.icon className="size-5" aria-hidden />
            {n.to === "/review" && reviewCount > 0 && <span className="tnum absolute -right-3 -top-1.5 rounded-full bg-accent px-1.5 text-[10px] font-semibold text-brand-ink"><span aria-hidden data-testid="review-count">{reviewCount}</span><span className="sr-only">{reviewCount} waiting</span></span>}
          </span>
          {n.label}
        </NavLink>
      ))}
      <Sheet open={more} onOpenChange={setMore}>
        <button type="button" className="flex min-h-14 flex-col items-center justify-center gap-0.5 text-xs font-medium text-muted" onClick={() => setMore(true)} aria-label="More pages">
          <Menu className="size-5" aria-hidden />More
        </button>
        <SheetContent title="More">
          <ul className="grid gap-1">
            {MORE_NAV.map((n) => (
              <li key={n.to}><SheetClose asChild><Link to={n.to} className="flex min-h-12 items-center gap-3 rounded-[var(--radius-control)] px-3 font-medium hover:bg-surface-2"><n.icon className="size-5 text-muted" aria-hidden />{n.label}</Link></SheetClose></li>
            ))}
            {backend.kind === "server" && <li><a href="/api/docs" className="flex min-h-12 items-center gap-3 rounded-[var(--radius-control)] px-3 font-medium hover:bg-surface-2"><BookOpen className="size-5 text-muted" aria-hidden />API docs</a></li>}
          </ul>
          {serving && <p className="mt-3 border-t border-line pt-3 text-sm text-muted">{serving}</p>}
        </SheetContent>
      </Sheet>
    </nav>
  );
}

export function Footer() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto max-w-[1200px] px-4 pb-24 pt-8 text-sm text-muted md:px-6 lg:pb-10">
        <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3">
          <div><Logo size="sm" className="-ml-0.5" /><p>Built by Goundla Lasya Priya</p></div>
          <ul className="flex flex-wrap gap-x-5 gap-y-1">
            {REPO_URL && <li><a className="inline-flex min-h-8 items-center underline-offset-4 hover:text-ink hover:underline" href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a></li>}
            <li><Link className="inline-flex min-h-8 items-center underline-offset-4 hover:text-ink hover:underline" to="/model">Model card</Link></li>
            <li><Link className="inline-flex min-h-8 items-center underline-offset-4 hover:text-ink hover:underline" to="/how-it-works">How it works</Link></li>
          </ul>
        </div>
        <p className="mt-4">Tested on bin photos only. Not yet tested on conveyor photos.</p>
      </div>
    </footer>
  );
}

export function PageHeader({ title, lead, eyebrow, children }: { title: string; lead?: React.ReactNode; eyebrow?: string; children?: React.ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
      <div className="min-w-0">
        {eyebrow && <p className="eyebrow mb-2">{eyebrow}</p>}
        <h1>{title}</h1>
        {lead && <p className="mt-2 max-w-3xl text-muted">{lead}</p>}
      </div>
      {children}
    </div>
  );
}
