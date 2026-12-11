import { ArrowDown, ArrowUp, ChevronsUpDown, Search } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { cn } from "../../utils";
import { Button } from "./button";
import { Input } from "./input";

export interface Column<T> {
  id: string;
  header: string;
  cell: (row: T) => ReactNode;
  sort?: (a: T, b: T) => number;
  numeric?: boolean;
  /** Text this column contributes to the search box. */
  text?: (row: T) => string;
  /** Hide this column in the mobile card layout. */
  hideOnCard?: boolean;
}

interface Props<T> {
  caption: string;
  rows: T[];
  columns: Column<T>[];
  rowKey: (row: T) => string;
  onRowClick?: (row: T) => void;
  pageSize?: number;
  searchable?: boolean;
  searchLabel?: string;
  toolbar?: ReactNode;
  empty?: ReactNode;
  rowTestId?: string;
}

/** Sortable, searchable, paginated table with a sticky header. Below 768 px each row becomes a card. */
export function DataTable<T>({ caption, rows, columns, rowKey, onRowClick, pageSize = 10, searchable, searchLabel = "Search", toolbar, empty, rowTestId }: Props<T>) {
  const [sort, setSort] = useState<{ id: string; dir: 1 | -1 } | null>(null);
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);

  const view = useMemo(() => {
    const needle = q.trim().toLowerCase();
    let out = needle ? rows.filter((r) => columns.some((c) => c.text?.(r).toLowerCase().includes(needle))) : rows;
    const col = columns.find((c) => c.id === sort?.id);
    if (col?.sort && sort) out = [...out].sort((a, b) => col.sort!(a, b) * sort.dir);
    return out;
  }, [rows, columns, q, sort]);
  const pages = Math.max(1, Math.ceil(view.length / pageSize));
  const cur = Math.min(page, pages - 1);
  const slice = view.slice(cur * pageSize, cur * pageSize + pageSize);
  const toggle = (id: string) => setSort((s) => (s?.id !== id ? { id, dir: 1 } : s.dir === 1 ? { id, dir: -1 } : null));
  const open = (r: T) => onRowClick?.(r);

  return (
    <div>
      {(searchable || toolbar) && (
        <div className="mb-3 flex flex-wrap items-center gap-3">
          {searchable && (
            <div className="relative min-w-48 flex-1">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted" aria-hidden />
              <Input aria-label={searchLabel} placeholder={`${searchLabel}…`} className="pl-9" value={q} onChange={(e) => (setQ(e.target.value), setPage(0))} />
            </div>
          )}
          {toolbar}
        </div>
      )}
      {view.length === 0 ? (empty ?? <p className="rounded-card border border-line bg-surface p-8 text-center text-muted">Nothing to show.</p>) : (
        <>
          <div role="region" aria-label={caption} tabIndex={0} className="hidden max-h-[70vh] overflow-auto rounded-card border border-line bg-surface shadow-xs md:block">
            <table className="w-full border-collapse text-sm">
              <caption className="sr-only">{caption}</caption>
              <thead className="sticky top-0 z-10">
                <tr>
                  {columns.map((c) => {
                    const s = sort?.id === c.id ? sort.dir : 0;
                    return (
                      <th key={c.id} scope="col" aria-sort={s === 1 ? "ascending" : s === -1 ? "descending" : undefined}
                        className={cn("whitespace-nowrap border-b border-line bg-surface-2 px-3 py-2.5 text-xs font-medium uppercase tracking-wide text-muted", c.numeric ? "text-right" : "text-left")}>
                        {c.sort ? (
                          <button type="button" onClick={() => toggle(c.id)} className="inline-flex min-h-8 items-center gap-1 uppercase hover:text-ink">
                            {c.header}{s === 1 ? <ArrowUp className="size-3" aria-hidden /> : s === -1 ? <ArrowDown className="size-3" aria-hidden /> : <ChevronsUpDown className="size-3 opacity-50" aria-hidden />}
                          </button>
                        ) : c.header}
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {slice.map((r) => (
                  <tr key={rowKey(r)} data-testid={rowTestId} tabIndex={onRowClick ? 0 : undefined}
                    onClick={onRowClick && (() => open(r))}
                    onKeyDown={onRowClick && ((e) => (e.key === "Enter" ? open(r) : undefined))}
                    className={cn("border-b border-line transition-colors duration-150 last:border-b-0", onRowClick && "cursor-pointer hover:bg-surface-2")}>
                    {columns.map((c) => <td key={c.id} className={cn("px-3 py-2.5 align-middle", c.numeric && "tnum text-right")}>{c.cell(r)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="space-y-3 md:hidden">
            {slice.map((r) => (
              <li key={rowKey(r)}>
                <div role={onRowClick ? "button" : undefined} tabIndex={onRowClick ? 0 : undefined} onClick={onRowClick && (() => open(r))}
                  onKeyDown={onRowClick && ((e) => (e.key === "Enter" ? open(r) : undefined))}
                  className="rounded-card border border-line bg-surface p-4 shadow-xs">
                  <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
                    {columns.filter((c) => !c.hideOnCard).map((c) => (
                      <div key={c.id} className="contents"><dt className="text-muted">{c.header}</dt><dd className={cn("text-right", c.numeric && "tnum")}>{c.cell(r)}</dd></div>
                    ))}
                  </dl>
                </div>
              </li>
            ))}
          </ul>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-sm text-muted">
            <span className="tnum whitespace-nowrap">Page {cur + 1} of {pages} · {view.length} rows</span>
            <div className="flex gap-2">
              <Button variant="secondary" size="sm" disabled={cur === 0} onClick={() => setPage(cur - 1)}>Previous</Button>
              <Button variant="secondary" size="sm" disabled={cur >= pages - 1} onClick={() => setPage(cur + 1)}>Next</Button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
