import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  resolve: { dedupe: ['three'] },
  optimizeDeps: { entries: ['index.html'] },
  server: { port: 3000, host: '0.0.0.0', allowedHosts: true },
});
