import { Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ReactNode } from "react";
import { Card } from "./ui/card";
import { SimpleTable, Td, Th, Tr } from "./ui/table";

export interface DayRow { day: string; clean: number; needs_review: number; contaminated: number }
export interface BinRate { name: string; rate: number; checks: number }
export interface VerdictRow { name: string; value: number }

const axis = { fontSize: 12, fill: "var(--muted)" };
const tip = { contentStyle: { background: "var(--surface)", border: "1px solid var(--line)", borderRadius: 10, color: "var(--ink)", fontSize: 13 }, cursor: { fill: "var(--surface-2)" } };
const VERDICT_FILL = ["var(--ink)", "var(--muted)", "var(--neutral-3)"]; // warm neutrals: plum is never used for data

function ChartCard({ title, summary, table, children }: { title: string; summary: string; table: ReactNode; children: ReactNode }) {
  return (
    <Card className="p-4">
      <h2 className="t-h3 mb-3 !text-base">{title}</h2>
      <div role="img" aria-label={summary}>{children}</div>
      <details className="mt-3 text-sm">
        <summary className="min-h-8 cursor-pointer font-medium text-accent-text">View as table</summary>
        <div className="mt-2">{table}</div>
      </details>
    </Card>
  );
}

export default function DashboardCharts({ days, bins, verdicts, extra }: { days: DayRow[]; bins: BinRate[]; verdicts: VerdictRow[]; extra?: ReactNode }) {
  const verdictTotal = verdicts.reduce((n, v) => n + v.value, 0);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <ChartCard title="Checks over time, by result"
        summary={`Stacked bars of checks per day. ${days.map((d) => `${d.day}: ${d.clean} clean, ${d.needs_review} needs review, ${d.contaminated} contaminated`).join("; ")}.`}
        table={<SimpleTable caption="Checks per day by result"><thead><tr><Th>Day</Th><Th>Clean</Th><Th>Needs review</Th><Th>Contaminated</Th></tr></thead>
          <tbody>{days.map((d) => <Tr key={d.day}><Td>{d.day}</Td><Td>{d.clean}</Td><Td>{d.needs_review}</Td><Td>{d.contaminated}</Td></Tr>)}</tbody></SimpleTable>}>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={days} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
            <CartesianGrid stroke="var(--line)" vertical={false} />
            <XAxis dataKey="day" tickFormatter={(d: string) => d.slice(5)} minTickGap={16} tick={axis} tickLine={false} axisLine={{ stroke: "var(--line)" }} />
            <YAxis allowDecimals={false} tick={axis} tickLine={false} axisLine={false} />
            <Tooltip {...tip} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar isAnimationActive={false} dataKey="clean" name="Clean" stackId="d" fill="var(--clean-dot)" maxBarSize={48} />
            <Bar isAnimationActive={false} dataKey="needs_review" name="Needs review" stackId="d" fill="var(--review-dot)" maxBarSize={48} />
            <Bar isAnimationActive={false} dataKey="contaminated" name="Contaminated" stackId="d" fill="var(--bad-dot)" radius={[4, 4, 0, 0]} maxBarSize={48} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard title="Contamination rate by bin"
        summary={`Horizontal bars, highest first. ${bins.map((b) => `${b.name}: ${b.rate.toFixed(0)}% of ${b.checks} checks`).join("; ")}.`}
        table={<SimpleTable caption="Contamination rate by bin"><thead><tr><Th>Bin</Th><Th>Checks</Th><Th>Rate</Th></tr></thead>
          <tbody>{bins.map((b) => <Tr key={b.name}><Td>{b.name}</Td><Td>{b.checks}</Td><Td>{b.rate.toFixed(1)}%</Td></Tr>)}</tbody></SimpleTable>}>
        <ResponsiveContainer width="100%" height={Math.max(180, bins.length * 36 + 30)}>
          <BarChart data={bins} layout="vertical" margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="var(--line)" horizontal={false} />
            <XAxis type="number" domain={[0, 100]} unit="%" tick={axis} tickLine={false} axisLine={false} />
            <YAxis type="category" dataKey="name" width={118} tick={axis} tickLine={false} axisLine={false} />
            <Tooltip {...tip} formatter={(v) => `${Number(v).toFixed(1)}%`} />
            <Bar isAnimationActive={false} dataKey="rate" name="Contaminated" fill="var(--bad-dot)" radius={[0, 4, 4, 0]} maxBarSize={22} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>

      <ChartCard title="Reviewer verdicts"
        summary={verdictTotal ? `Donut of ${verdictTotal} verdicts. ${verdicts.map((v) => `${v.name}: ${v.value}`).join("; ")}.` : "No verdicts yet."}
        table={<SimpleTable caption="Reviewer verdicts"><thead><tr><Th>Verdict</Th><Th>Count</Th></tr></thead>
          <tbody>{verdicts.map((v) => <Tr key={v.name}><Td>{v.name}</Td><Td>{v.value}</Td></Tr>)}</tbody></SimpleTable>}>
        {verdictTotal === 0 ? <p className="grid h-[220px] place-items-center text-center text-sm text-muted">No verdicts yet. Review a flagged photo to see them here.</p> : (
          <ResponsiveContainer width="100%" height={240}>
            <PieChart>
              <Pie isAnimationActive={false} data={verdicts} dataKey="value" nameKey="name" innerRadius={58} outerRadius={88} paddingAngle={2} stroke="var(--surface)" strokeWidth={2}>
                {verdicts.map((v, i) => <Cell key={v.name} fill={VERDICT_FILL[i % VERDICT_FILL.length]} />)}
              </Pie>
              <Tooltip {...tip} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
            </PieChart>
          </ResponsiveContainer>
        )}
      </ChartCard>
      {extra}
    </div>
  );
}
