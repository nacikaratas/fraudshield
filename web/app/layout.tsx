import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'fraudshield · analyst console',
  description: 'Real-time card fraud scoring with a manual review queue',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
