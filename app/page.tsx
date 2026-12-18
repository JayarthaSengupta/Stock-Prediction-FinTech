import { readFile } from 'node:fs/promises';
import path from 'node:path';
import Dashboard from '@/components/Dashboard';
import type { DashboardData } from '@/lib/types';

export const dynamic = 'force-dynamic';

export default async function Home() {
  let data: DashboardData;
  try {
    const file = path.join(process.cwd(), 'data', 'dashboard.json');
    data = JSON.parse(await readFile(file, 'utf8')) as DashboardData;
  } catch {
    return (
      <main className="shell setup-shell">
        <header className="topbar"><div className="wordmark">FIELDNOTES <span>/ EQUITY RESEARCH</span></div><div className="top-meta">NSE <i /> HISTORICAL STUDY</div></header>
        <section className="intro"><div className="eyebrow">COMPANY NOTE <span>·</span> ETERNAL.NS</div><h1>Eternal Limited</h1><p className="dek">The dashboard is ready. Run the Python pipeline to populate it with your actual analysis and forecast outputs.</p></section>
        <section className="setup-panel"><h2>Dashboard data has not been generated yet.</h2><p>From the project root, install the Python dependencies and run:</p><pre>python python/run_pipeline.py</pre><p>Save your exact Phase 1 and Phase 2 scripts as <code>python/phase1_analysis.py</code> and <code>python/phase2_forecasting.py</code>. Set <code>ETERNAL_CSV_PATH</code> if your CSV is not at the default location.</p></section>
      </main>
    );
  }
  return <Dashboard data={data} />;
}
