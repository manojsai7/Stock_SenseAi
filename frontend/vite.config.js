import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { fileURLToPath, URL } from 'node:url';
import { readdirSync, readFileSync } from 'node:fs';

export default defineConfig({
  plugins: [react(), tailwindcss(), {
    name: 'published-evaluation-reports',
    apply: 'build',
    generateBundle() {
      for (const study of ['current', 'paper','rolling']) {
        const dir = new URL(study==='rolling'?'../models_study/':'../models_price/' + study + '/', import.meta.url);
        for (const symbol of readdirSync(dir).filter(name=>name.endsWith('.NS'))) {
          this.emitFile({type:'asset', fileName:'reports/'+study+'/'+symbol+'.json',
            source: readFileSync(new URL(symbol+'/report.json', dir))});
        }
      }
    }
  }],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/recharts/') || id.includes('/node_modules/victory-vendor/')) return 'recharts-vendor';
          if (id.includes('/node_modules/@visx/') || id.includes('/node_modules/d3-array/')) return 'ohlc-vendor';
          if (id.includes('/node_modules/motion/') || id.includes('/node_modules/motion-dom/') || id.includes('/node_modules/motion-utils/')) return 'motion-vendor';
          if (id.includes('/node_modules/animejs/')) return 'anime-vendor';
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.STOCKSENSE_API || 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
