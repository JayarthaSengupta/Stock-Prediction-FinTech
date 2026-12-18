'use client';
import { useState } from 'react';
import Plot from './Plot';
type Trace = { x: (string | number)[]; y: (number | null)[]; name: string; type?: 'scatter' | 'bar'; mode?: string; line?: Record<string, unknown>; fill?: string; fillcolor?: string; marker?: Record<string, unknown>; hovertemplate?: string };
type Props = { number: string; title: string; subtitle?: string; traces: Trace[]; yTitle?: string; height?: number; kind?: 'line' | 'heatmap'; z?: (number | null)[][]; xLabels?: string[]; yLabels?: string[]; className?: string };
export default function ChartCard(props: Props) {
  const [expanded, setExpanded] = useState(false);
  return <section className={`chart-card ${props.className || ''} ${expanded ? 'expanded' : ''}`}>
    <div className="chart-head"><div><div className="chart-kicker">FIG. {props.number}</div><h3>{props.title}</h3>{props.subtitle && <p>{props.subtitle}</p>}</div><button className="expand" onClick={() => setExpanded(v => !v)} aria-label={expanded ? 'Collapse chart' : 'Expand chart'}>{expanded ? '↙' : '↗'}</button></div>
    <Plot traces={props.traces} height={expanded ? 520 : props.height || 235} yTitle={props.yTitle} kind={props.kind} z={props.z} xLabels={props.xLabels} yLabels={props.yLabels} />
  </section>;
}
