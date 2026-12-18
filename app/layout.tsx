import type { Metadata } from 'next';
import './globals.css';
export const metadata: Metadata = { title: 'Eternal — Equity Research', description: 'Historical analysis and experimental LSTM forecasting for Eternal Limited.' };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) { return <html lang="en"><body>{children}</body></html>; }
