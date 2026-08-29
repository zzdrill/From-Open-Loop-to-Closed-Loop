import type { Metadata } from 'next';
import './globals.css';

const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

export const metadata: Metadata = {
  title: 'From Open Loop to Closed Loop | ECCV 2026',
  description: 'A training-free, model-agnostic test-time optimization framework for reference-consistent image generation.',
  icons: { icon: `${basePath}/favicon.png` },
  metadataBase: new URL('https://zzdrill.github.io/From-Open-Loop-to-Closed-Loop/'),
  openGraph: {
    title: 'From Open Loop to Closed Loop',
    description: 'Reference-Consistent Image Generation · ECCV 2026',
    type: 'website',
    images: [{
      url: 'https://zzdrill.github.io/From-Open-Loop-to-Closed-Loop/og.png',
      width: 1731,
      height: 909,
      alt: 'From Open Loop to Closed Loop — Reference-Consistent Image Generation',
    }],
  },
  twitter: {
    card: 'summary_large_image',
    title: 'From Open Loop to Closed Loop',
    description: 'Reference-Consistent Image Generation · ECCV 2026',
    images: ['https://zzdrill.github.io/From-Open-Loop-to-Closed-Loop/og.png'],
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
