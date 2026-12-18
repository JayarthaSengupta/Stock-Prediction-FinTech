export type NullableSeries = (number | null)[];
export type DashboardData = {
  meta: { symbol: string; company: string; currency: string; latestDate: string; observations: number; startDate: string; endDate: string; isDemo: false; generatedAt?: string };
  summary: { latestClose: number; totalReturn: number; dailyVolatility: number; dailyReturnMean: number | null; dailyReturnMax: number | null; dailyReturnMin: number | null; volatility20d: number | null; volatility60d: number | null; ma20: number | null; ma50: number | null; ma200: number | null; ma20Slope: number | null; ma50Slope: number | null; priceVs20: number | null; priceVs50: number | null; atr14: number | null; atrPercent: number | null; bestYear: number; bestYearReturn: number; worstYear: number; worstYearReturn: number };
  history: { dates: string[]; close: NullableSeries; dailyReturns: NullableSeries; vol20: NullableSeries; vol60: NullableSeries; ma20: NullableSeries; ma50: NullableSeries; ma200: NullableSeries; ma20Slope: NullableSeries; ma50Slope: NullableSeries; priceVs20: NullableSeries; priceVs50: NullableSeries };
  monthly: { years: number[]; months: string[]; returns: (number | null)[][]; averageDailyReturn: NullableSeries; monthlyStats: Record<string, number | null> };
  yearly: { year: number; firstClose: number | null; lastClose: number | null; return: number | null }[];
  descriptive: Record<string, Record<string, number | null>>;
  forecast: { dates: string[]; mean: number[]; median: number[]; p10: number[]; p90: number[]; lastClose: number; meanDay30: number; medianDay30: number; expectedReturn: number; medianReturn: number; p10Price: number; p90Price: number; p10Return: number; p90Return: number; positiveFrequency: number; negativeFrequency: number; unchangedFrequency: number; status: string; signal: string; distributionNote: string };
  backtest: { horizon: number; observations: number; mae: number; rmse: number; directionalAccuracy: number; brier: number; baselineBrier: number; brierSkill: number | null; naiveMae: number; tn: number; fp: number; fn: number; tp: number }[];
  calibration: { horizon: number; bin: string; count: number; predicted: number; observed: number }[];
  backtestRows: Record<string, string | number | null>[];
};
