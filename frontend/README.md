# KAIROS frontend (React + Vite)

A chat UI for the KAIROS engine. Talks to the FastAPI backend (`kairos/api.py`).

## Run

```bash
# 1) start the backend (from repo root)
uvicorn kairos.api:app --port 8000

# 2) start the frontend
cd frontend
npm install
npm run dev        # opens http://localhost:5173
```

The API URL defaults to `http://localhost:8000`. To point elsewhere, set
`window.KAIROS_API` before the app loads, or edit the `API` constant in `src/App.jsx`.
