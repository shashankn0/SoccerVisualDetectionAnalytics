import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ command, mode }) => {
    const env = loadEnv(mode, '.', '');
    // Inline the Gemini key only for the local dev server so builds never contain it
    const geminiKey = command === 'serve' ? env.GEMINI_API_KEY || '' : '';
    return {
      server: {
        port: 3000,
      },
      plugins: [react()],
      define: {
        'process.env.API_KEY': JSON.stringify(geminiKey),
        'process.env.GAME_STATE_URL': JSON.stringify(env.GAME_STATE_URL || '')
      }
    };
});
