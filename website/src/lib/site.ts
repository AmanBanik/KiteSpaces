export const SITE = {
  name: 'KiteSpaces',
  version: 'v1.0.1',
  launchDate: '2026-12-28',
  modifiedDate: '2026-12-31',
  origin: 'https://amanbanik.github.io',
  baseUrl: 'https://amanbanik.github.io/KiteSpaces',
  repoUrl: 'https://github.com/AmanBanik/KiteSpaces',
  issuesUrl: 'https://github.com/AmanBanik/KiteSpaces/issues',
  releaseUrl: 'https://github.com/AmanBanik/KiteSpaces/releases/tag/v1.0.1',
  downloadBase: 'https://github.com/AmanBanik/KiteSpaces/releases/download/v1.0.1',
  author: {
    name: 'Aman Banik',
    github: 'https://github.com/AmanBanik',
    x: 'https://x.com/AlphedDotDev',
    linkedin: 'https://www.linkedin.com/in/aman-alph-ed',
  },
  colophon: 'CuratedWithCompute',
} as const;

export function breadcrumbJsonLd(pageName: string, pagePath: string) {
  return {
    '@type': 'BreadcrumbList',
    itemListElement: [
      {
        '@type': 'ListItem',
        position: 1,
        name: 'KiteSpaces',
        item: `${SITE.baseUrl}/`,
      },
      {
        '@type': 'ListItem',
        position: 2,
        name: pageName,
        item: `${SITE.baseUrl}${pagePath}`,
      },
    ],
  };
}

/**
 * Resolves any site-relative path cleanly against Astro's configured `base` (`/KiteSpaces/`).
 */
export function url(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, '');
  if (path === '' || path === '/') {
    return `${base}/`;
  }
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${base}${normalized}`;
}

export interface ReleaseAsset {
  id: string;
  platform: 'windows' | 'linux';
  label: string;
  detail: string;
  filename: string;
  sizeLabel: string;
  bytes: string;
  verifyCmd: string;
  primary?: boolean;
}

export const RELEASE_ASSETS: readonly ReleaseAsset[] = [
  {
    id: 'win-msi',
    platform: 'windows',
    label: 'Windows 11 Installer (.msi)',
    detail: 'x64 · Branded WiX v5 wizard, install path picker, PDF association & launch-on-exit',
    filename: 'KiteSpaces-1.0.1-windows-x64.msi',
    sizeLabel: '36.8 MB',
    bytes: '36,794,368 B',
    verifyCmd: 'Get-FileHash .\\KiteSpaces-1.0.1-windows-x64.msi -Algorithm SHA256',
    primary: true,
  },
  {
    id: 'win-zip',
    platform: 'windows',
    label: 'Windows 11 Portable (.zip)',
    detail: 'x64 · No install required; user-scoped HKCU registration fallback',
    filename: 'KiteSpaces-1.0.1-windows-x64.zip',
    sizeLabel: '41.7 MB',
    bytes: '41,717,766 B',
    verifyCmd: 'Get-FileHash .\\KiteSpaces-1.0.1-windows-x64.zip -Algorithm SHA256',
  },
  {
    id: 'linux-deb',
    platform: 'linux',
    label: 'Debian / Ubuntu (.deb)',
    detail: 'amd64 · Ubuntu 22.04+ (libc6 >= 2.35), bundles X11/xkbcommon/Wayland deps, recommends zenity',
    filename: 'kitespaces_1.0.1_amd64.deb',
    sizeLabel: '36.1 MB',
    bytes: '36,078,704 B',
    verifyCmd: 'sha256sum -c kitespaces_1.0.1_amd64.deb.sha256',
    primary: true,
  },
  {
    id: 'linux-appimage',
    platform: 'linux',
    label: 'Portable AppImage',
    detail: 'x86_64 · Self-contained bundle with PDFium, ONNX Runtime, PP-OCRv4 & X11/xkbcommon libs',
    filename: 'KiteSpaces-1.0.1-x86_64.AppImage',
    sizeLabel: '42.5 MB',
    bytes: '42,498,552 B',
    verifyCmd: 'sha256sum -c KiteSpaces-1.0.1-x86_64.AppImage.sha256',
  },
];

export const BENCHMARK_HEADLINES = [
  {
    id: 'disk',
    title: 'Installed Disk Footprint',
    note: 'Windows, full bundle',
    kiteLabel: 'KiteSpaces v1.0.0',
    kiteValue: 86.2,
    kiteDisplay: '86.2 MB',
    acroLabel: 'Adobe Acrobat DC',
    acroValue: 1268.4,
    acroDisplay: '1,268.4 MB',
    delta: '93.2% smaller (14.7x)',
  },
  {
    id: 'launch',
    title: 'Launch-to-Window Latency',
    note: '5-run median, warm cache',
    kiteLabel: 'KiteSpaces v1.0.0',
    kiteValue: 31.6,
    kiteDisplay: '31.6 ms',
    acroLabel: 'Adobe Acrobat DC',
    acroValue: 103.3,
    acroDisplay: '103.3 ms',
    delta: '3.3x faster (69.4% lower)',
  },
  {
    id: 'idle-ram',
    title: 'Idle RAM (No PDF Open)',
    note: 'WorkingSet, all processes',
    kiteLabel: 'KiteSpaces v1.0.0 (1 proc)',
    kiteValue: 70.9,
    kiteDisplay: '70.9 MB',
    acroLabel: 'Adobe Acrobat DC (4 procs)',
    acroValue: 402.4,
    acroDisplay: '402.4 MB',
    delta: '82.4% lower (5.7x)',
  },
  {
    id: 'heavy-ram',
    title: 'Heavy PDF RAM (24.76 MB)',
    note: 'WorkingSet, 0% idle CPU',
    kiteLabel: 'KiteSpaces v1.0.0 (1 proc)',
    kiteValue: 278.1,
    kiteDisplay: '278.1 MB',
    acroLabel: 'Adobe Acrobat DC (6 procs)',
    acroValue: 792.5,
    acroDisplay: '792.5 MB',
    delta: '64.9% lower (2.8x)',
  },
] as const;

export const RAW_LAUNCH_RUNS = {
  kitespaces: {
    runs: ['65.9 ms', '78.6 ms', '31.1 ms', '29.7 ms', '31.6 ms'],
    min: '29.7 ms',
    median: '31.6 ms',
    max: '78.6 ms',
  },
  acrobat: {
    runs: ['369.3 ms', '103.2 ms', '149.2 ms', '103.3 ms', '101.3 ms'],
    min: '101.3 ms',
    median: '103.3 ms',
    max: '369.3 ms',
  },
} as const;
