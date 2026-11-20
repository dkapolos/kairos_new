# Cloud deployment (Vercel + Fly.io)

Frontend on Vercel, API on Fly.io. The cloud backend serves only the hosted
LLMs (Kimi, Gemini) — `KAIROS_CLOUD_ONLY=1`, no GPU, no Ollama. Ollama/Qwen
stays on your own machine (run the API locally for that, see the ngrok setup).

## 1. API
    fly launch --no-deploy --copy-config --name kairos-api   # from repo root
    fly volumes create kairos_state --size 5 --region ord
    fly secrets set KAIROS_API_KEY=<random> \
        KAIROS_CORS_ORIGINS=https://<your-app>.vercel.app \
        KAIROS_KIMI_API_KEY=<key> KAIROS_GEMINI_API_KEY=<key>
    fly deploy        # must run locally: data/ and outputs/*.pt are gitignored

## 2. Frontend
In Vercel: root directory `frontend`, env vars
`VITE_KAIROS_API=https://kairos-api.fly.dev` and `VITE_KAIROS_API_KEY=<same key>`.

Caveat: a key in a Vite env var is visible in the browser bundle. It only stops
casual abuse; the rate limits are the real protection for a public demo.
