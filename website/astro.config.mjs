import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://amanbanik.github.io',
  base: '/KiteSpaces',
  output: 'static',
  trailingSlash: 'always',
  build: {
    format: 'directory',
  },
});
