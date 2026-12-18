'use client';
import { useMemo, useState } from 'react';
import ChartCard from '@/components/ChartCard';
import type { DashboardData } from '@/lib/types';

const money = (v: number | null) => v == null ? '—' : `₹${v.toLocaleString('en-IN', { maximumFractionDigits: 2 })}`;
const pct = (v: number, digits = 2) => `${v > 0 ? '+' : ''}${v.toFixed(digits)}%`;
const metric = (v: number | null, digits = 2, suffix = '') => v == null ? '—' : `${v.toFixed(digits)}${suffix}`;
export default function Dashboard({ data: d }: { data: DashboardData }) {
  type HistoricalRange = '1M' | '3M' | '6M' | '1Y' | '5Y';
  const [range, setRange] = useState<HistoricalRange>('1Y');
  const startIndex = useMemo(() => ({ '1M': d.history.dates.length - 22, '3M': d.history.dates.length - 66, '6M': d.history.dates.length - 126, '1Y': d.history.dates.length - 252, '5Y': 0, ALL: 0 }[range] ?? 0), [range, d.history.dates.length]);
  const dates = d.history.dates.slice(startIndex);
  const s = (values: (number | null)[], name: string, color: string, width = 1.7) => ({ x: dates, y: values.slice(startIndex), name, line: { color, width } });
  const history = d.history;
  const forecastTraces = [
    { x: history.dates.slice(-90), y: history.close.slice(-90), name: 'Historical close', line: { color: '#342b29', width: 2 } },
    { x: [history.dates[history.dates.length - 1], ...d.forecast.dates], y: [d.forecast.lastClose, ...d.forecast.mean], name: 'Forecast mean', line: { color: '#7b263a', width: 2.4, dash: 'dash' } },
    { x: d.forecast.dates, y: d.forecast.p90, name: 'P90', line: { color: 'rgba(123,38,58,.35)', width: 1, dash: 'dot' } },
    { x: d.forecast.dates, y: d.forecast.p10, name: 'P10', line: { color: 'rgba(123,38,58,.35)', width: 1, dash: 'dot' }, fill: 'tonexty', fillcolor: 'rgba(123,38,58,.10)' }
  ];
  const fmt = (v: number | null) => money(v);
  return <main className="shell">
    <header className="topbar"><div className="wordmark">FIELDNOTES <span>/ EQUITY RESEARCH</span></div><div className="top-meta">NSE <i /> HISTORICAL STUDY</div></header>
    <section className="intro"><div className="eyebrow">COMPANY NOTE <span>·</span> {d.meta.symbol}</div><h1>Eternal Limited</h1><p className="dek">A quantitative study of historical price behaviour, volatility and experimental return forecasting.</p><div className="intro-foot"><span>DATA PERIOD {d.meta.startDate} — {d.meta.endDate}</span><span>{d.meta.observations.toLocaleString('en-IN')} PRICE OBSERVATIONS</span><span>LAST OBSERVATION {d.meta.latestDate}</span></div></section>
    <div className="data-notice"><strong>MODEL NOTE</strong> — Historical metrics are calculated from the supplied dataset. Forecast percentiles are Monte Carlo dropout outputs, not guaranteed confidence intervals or calibrated real-world probabilities.</div>
    <section className="quote-strip"><div><span className="metric-label">LATEST CLOSE</span><strong>{fmt(d.summary.latestClose)}</strong><small>INR · {d.meta.latestDate}</small></div><div><span className="metric-label">TOTAL PRICE CHANGE</span><strong className={d.summary.totalReturn >= 0 ? 'positive' : 'negative'}>{pct(d.summary.totalReturn)}</strong><small>FIRST TO LAST CLOSE</small></div><div><span className="metric-label">DAILY VOLATILITY</span><strong>{d.summary.dailyVolatility.toFixed(2)}%</strong><small>STANDARD DEVIATION</small></div><div><span className="metric-label">ATR · 14 DAY</span><strong>{fmt(d.summary.atr14)}</strong><small>{d.summary.atrPercent == null ? '—' : `${d.summary.atrPercent.toFixed(2)}% OF CLOSE`}</small></div></section>
    <section className="detail-strip" aria-label="Latest technical readings">
      <div><span>20D ANNUALISED VOLATILITY</span><b>{metric(d.summary.volatility20d, 2, '%')}</b></div>
      <div><span>60D ANNUALISED VOLATILITY</span><b>{metric(d.summary.volatility60d, 2, '%')}</b></div>
      <div><span>20D / 50D / 200D MA</span><b>{money(d.summary.ma20)} / {money(d.summary.ma50)} / {money(d.summary.ma200)}</b></div>
      <div><span>20D / 50D MA SLOPE</span><b>{metric(d.summary.ma20Slope, 3, '%')} / {metric(d.summary.ma50Slope, 3, '%')}</b></div>
      <div><span>PRICE VS 20D / 50D MA</span><b>{metric(d.summary.priceVs20, 2, '%')} / {metric(d.summary.priceVs50, 2, '%')}</b></div>
      <div><span>DAILY RETURN RANGE</span><b>{metric(d.summary.dailyReturnMin, 2, '%')} / {metric(d.summary.dailyReturnMax, 2, '%')}</b></div>
    </section>
    <div className="section-line"><h2>01 <span>PRICE & FORECAST</span></h2><div className="range-control" aria-label="Historical chart date range">{(['1M','3M','6M','1Y','5Y'] as HistoricalRange[]).map(r => <button key={r} className={range === r ? 'selected' : ''} onClick={() => setRange(r)}>{r}</button>)}</div></div>
    <section className="primary-grid">
      <ChartCard number="08" title="LSTM recursive forecast" subtitle="30-trading-day projection · Monte Carlo dropout distribution" traces={forecastTraces} yTitle="Price (INR)" height={390} className="hero-chart" />
      <div className="side-stack">
        <ChartCard number="01" title="Historical closing price" subtitle="Daily closing price · INR" traces={[s(history.close,'Close','#7b263a',2)]} yTitle="INR" height={190} />
        <ChartCard number="02" title="Daily returns" subtitle="Session-over-session percentage change" traces={[{ x: dates, y: history.dailyReturns.slice(startIndex), name: 'Daily return', type: 'bar', marker: { color: '#a77b70' } }]} yTitle="%" height={190} />
        <ChartCard number="03" title="Rolling volatility" subtitle="Annualised standard deviation · 252 sessions" traces={[s(history.vol20,'20-day','#7b263a'),s(history.vol60,'60-day','#9c8b70')]} yTitle="% annualised" height={190} />
      </div>
    </section>
    <div className="section-line lower-heading"><h2>02 <span>MARKET STRUCTURE & SEASONALITY</span></h2><span className="section-note">EXPLORATORY ANALYSIS · PHASE 1</span></div>
    <section className="bottom-grid">
      <ChartCard number="04" title="Moving averages" subtitle="Close against 50-day and 200-day averages" traces={[s(history.close,'Close','#342b29'),s(history.ma50,'50-day MA','#7b263a'),s(history.ma200,'200-day MA','#9c8b70')]} yTitle="INR" height={220} />
      <ChartCard number="05" title="MA slope & relative price" subtitle="Four independently selectable series" traces={[s(history.ma20Slope,'20-day MA slope','#7b263a'),s(history.ma50Slope,'50-day MA slope','#b58b72'),s(history.priceVs20,'Price vs 20-day MA','#566d5c'),s(history.priceVs50,'Price vs 50-day MA','#9a9b76')]} yTitle="%" height={220} />
      <ChartCard number="06" title="Monthly returns" subtitle="Compounded monthly return by calendar year" traces={[]} kind="heatmap" z={d.monthly.returns} xLabels={d.monthly.months} yLabels={d.monthly.years.map(String)} height={220} />
      <ChartCard number="07" title="Calendar seasonality" subtitle="Average daily return grouped by month" traces={[{ x: d.monthly.months, y: d.monthly.averageDailyReturn, name: 'Average daily return', type: 'bar', marker: { color: '#8b5b60' } }]} yTitle="% daily return" height={220} />
    </section>
    <section className="evaluation-grid phase1-tables">
      <div className="table-wrap"><div className="table-heading"><div><div className="chart-kicker">TABLE 01</div><h3>Yearly price performance</h3></div><p>First-to-last close within each calendar year.</p></div><div className="overflow"><table><thead><tr><th>YEAR</th><th>FIRST CLOSE</th><th>LAST CLOSE</th><th>RETURN</th></tr></thead><tbody>{d.yearly.map(r => <tr key={r.year}><td>{r.year}</td><td>{money(r.firstClose)}</td><td>{money(r.lastClose)}</td><td className={(r.return ?? 0) >= 0 ? 'positive' : 'negative'}>{r.return == null ? '—' : pct(r.return)}</td></tr>)}</tbody></table></div></div>
      <div className="table-wrap"><div className="table-heading"><div><div className="chart-kicker">TABLE 02</div><h3>Monthly return distribution</h3></div><p>Compounded monthly returns, decimal values converted to percent.</p></div><div className="overflow"><table><thead><tr><th>OBSERVATIONS</th><th>MEAN</th><th>STD. DEV.</th><th>MIN</th><th>MAX</th></tr></thead><tbody><tr><td>{metric(d.monthly.monthlyStats.count, 0)}</td><td>{metric(d.monthly.monthlyStats.mean == null ? null : d.monthly.monthlyStats.mean * 100, 2, '%')}</td><td>{metric(d.monthly.monthlyStats.std == null ? null : d.monthly.monthlyStats.std * 100, 2, '%')}</td><td>{metric(d.monthly.monthlyStats.min == null ? null : d.monthly.monthlyStats.min * 100, 2, '%')}</td><td>{metric(d.monthly.monthlyStats.max == null ? null : d.monthly.monthlyStats.max * 100, 2, '%')}</td></tr></tbody></table></div></div>
    </section>
    <div className="section-line"><h2>03 <span>MODEL EVALUATION</span></h2><span className="section-note">EXPANDING-WINDOW WALK-FORWARD BACKTEST</span></div>
    <section className="forecast-summary">
      <div className="forecast-lead"><span className="metric-label">DAY-30 MEAN FORECAST</span><strong>{fmt(d.forecast.meanDay30)}</strong><span className="return-value">{pct(d.forecast.expectedReturn)} expected return</span><p>Monte Carlo dropout output. Distribution percentiles are not guaranteed confidence intervals or calibrated real-world probabilities.</p></div>
      <div className="forecast-stats"><div><span>P10 PRICE</span><b>{fmt(d.forecast.p10Price)}</b><small>{pct(d.forecast.p10Return)}</small></div><div><span>MEDIAN PRICE</span><b>{fmt(d.forecast.medianDay30)}</b><small>{pct(d.forecast.medianReturn)}</small></div><div><span>P90 PRICE</span><b>{fmt(d.forecast.p90Price)}</b><small>{pct(d.forecast.p90Return)}</small></div><div><span>POSITIVE PATH FREQUENCY</span><b>{d.forecast.positiveFrequency.toFixed(1)}%</b><small>Not a calibrated probability</small></div></div>
      <div className="model-status"><span className="metric-label">HISTORICAL QUALIFICATION</span><strong>{d.forecast.status}</strong><span className="metric-label">MODEL INDICATION</span><b>{d.forecast.signal}</b></div>
    </section>
    <section className="table-wrap"><div className="table-heading"><div><div className="chart-kicker">TABLE 01</div><h3>Multi-horizon performance</h3></div><p>Forecasts are evaluated at each horizon independently.</p></div><div className="overflow"><table><thead><tr><th>HORIZON</th><th>ORIGINS</th><th>MAE</th><th>RMSE</th><th>DIRECTIONAL ACC.</th><th>BRIER</th><th>BASELINE BRIER</th><th>BRIER SKILL</th><th>NAIVE MAE</th></tr></thead><tbody>{d.backtest.map(r => <tr key={r.horizon}><td>{r.horizon} days</td><td>{r.observations}</td><td>{r.mae.toFixed(2)}</td><td>{r.rmse.toFixed(2)}</td><td>{r.directionalAccuracy.toFixed(1)}%</td><td>{r.brier.toFixed(3)}</td><td>{r.baselineBrier.toFixed(3)}</td><td>{metric(r.brierSkill, 3)}</td><td>{r.naiveMae.toFixed(2)}</td></tr>)}</tbody></table></div></section>
    <section className="evaluation-grid"><div className="table-wrap"><div className="table-heading"><div><div className="chart-kicker">TABLE 02</div><h3>30-day confusion matrix</h3></div></div><div className="confusion"><div></div><span>PRED. NEGATIVE</span><span>PRED. POSITIVE</span><b>ACTUAL NEGATIVE</b><strong>{d.backtest.find(r => r.horizon === 30)?.tn ?? '—'}</strong><strong>{d.backtest.find(r => r.horizon === 30)?.fp ?? '—'}</strong><b>ACTUAL POSITIVE</b><strong>{d.backtest.find(r => r.horizon === 30)?.fn ?? '—'}</strong><strong>{d.backtest.find(r => r.horizon === 30)?.tp ?? '—'}</strong></div></div>
      <div className="table-wrap"><div className="table-heading"><div><div className="chart-kicker">TABLE 03</div><h3>Probability calibration</h3></div><p>30-day forecast origin groups</p></div><div className="overflow"><table><thead><tr><th>PROBABILITY BIN</th><th>COUNT</th><th>PREDICTED</th><th>OBSERVED</th></tr></thead><tbody>{d.calibration.filter(r => r.horizon === 30).map(r => <tr key={r.bin}><td>{r.bin}</td><td>{r.count}</td><td>{(r.predicted * 100).toFixed(0)}%</td><td>{(r.observed * 100).toFixed(0)}%</td></tr>)}</tbody></table></div></div></section>
    <footer><span>ETERNAL LIMITED · QUANTITATIVE RESEARCH NOTE</span><span>EXPERIMENTAL MODEL · NOT INVESTMENT ADVICE</span></footer>
  </main>;
}
