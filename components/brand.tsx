import { asset } from '@/lib/site';

// Brand assets come from ms-swift asset/logo (copied by scripts/prepare-content.py):
// the horizontal lockup for light backgrounds plus the white variant for dark mode.
// Both are rendered and toggled through CSS because an <img> cannot recolour an svg.

export function Brand({ height = 28, className = '' }: { height?: number; className?: string }) {
  const width = Math.round(height * 2.5);
  return (
    <span className={`swift-logo ${className}`} style={{ height }}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={asset('/images/logo.svg')} alt="ms-swift" width={width} height={height} className="swift-logo-light" />
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={asset('/images/logo-white.svg')} alt="ms-swift" width={width} height={height} className="swift-logo-dark" />
    </span>
  );
}

/** Favicon links for every page that renders its own <head>. */
export function Favicon() {
  return (
    <>
      <link rel="icon" href={asset('/favicon.ico')} sizes="48x48" />
      <link rel="icon" href={asset('/favicon.svg')} type="image/svg+xml" />
      <link rel="apple-touch-icon" href={asset('/apple-touch-icon.png')} />
    </>
  );
}
