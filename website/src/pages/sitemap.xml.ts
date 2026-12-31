import type { APIRoute } from 'astro';
import { SITE } from '../lib/site';

const PAGES = [
  '/',
  '/docs/',
  '/benchmarks/',
  '/download/',
  '/policy/',
  '/credits/',
  '/licenses/',
];

export const GET: APIRoute = ({ site }) => {
  const origin = site ? site.toString().replace(/\/+$/, '') : SITE.origin;
  const urls = PAGES.map(
    (p) =>
      `  <url>\n    <loc>${origin}/KiteSpaces${p}</loc>\n    <lastmod>${SITE.modifiedDate}</lastmod>\n  </url>`
  ).join('\n');
  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`;
  return new Response(xml, {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
};
