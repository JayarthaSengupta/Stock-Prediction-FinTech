'use client';
import dynamic from 'next/dynamic';
import { useMemo } from 'react';
const Plotly = dynamic(() => import('react-plotly.js'), { ssr: false });

type Trace = { x: (string | number)[]; y: (number | null)[]; name: string; type?: 'scatter' | 'bar'; mode?: string; line?: Record<string, unknown>; fill?: string; fillcolor?: string; marker?: Record<string, unknown>; hovertemplate?: string };
type Props = { traces: Trace[]; height?: number; yTitle?: string; x?: string[]; kind?: 'line' | 'heatmap'; z?: (number | null)[][]; xLabels?: string[]; yLabels?: string[]; compact?: boolean };
export default function Plot({ traces, height = 240, yTitle = '', kind = 'line', z, xLabels, yLabels }: Props) {
  const data = useMemo(() => kind === 'heatmap' ? [{ type: 'heatmap' as const, x: xLabels, y: yLabels, z, colorscale: [[0, '#7b263a'], [.5, '#f3e9d8'], [1, '#56775e']], zmid: 0, colorbar: { ticksuffix: '%', thickness: 9, outlinewidth: 0 }, hovertemplate: '%{y} %{x}<br>%{z:.2f}%<extra></extra>' }] : traces.map(t => ({ ...t, type: t.type || 'scatter', mode: t.mode || 'lines', hovertemplate: t.hovertemplate || '%{x|%d %b %Y}<br>%{fullData.name}: %{y:.2f}<extra></extra>' })), [kind, traces, z, xLabels, yLabels]);
  return <Plotly data={data as never} config={{ responsive: true, displayModeBar: false, scrollZoom: false, doubleClick: false }} layout={{ autosize: true, height, margin: { l: 48, r: 12, t: 8, b: 38 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { family: 'Times New Roman, serif', color: '#342b29', size: 11 }, xaxis: { showgrid: false, linecolor: '#d9cbbE', tickfont: { size: 10 }, automargin: true }, yaxis: { title: { text: yTitle, font: { size: 10 } }, gridcolor: 'rgba(52,43,41,.10)', zerolinecolor: 'rgba(52,43,41,.25)', tickfont: { size: 10 }, automargin: true }, legend: { orientation: 'h', y: -0.23, x: 0, font: { size: 10 } }, hoverlabel: { bgcolor: '#342b29', bordercolor: '#342b29', font: { color: '#f3e9d8', family: 'Times New Roman, serif' } }, showlegend: true }} style={{ width: '100%' }} useResizeHandler />;
}
