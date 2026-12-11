# AI Powered Job Recommendation System

An NLP-based job matching project with a Flask web app, a Streamlit dashboard, resume text extraction, recommendation evaluation, and a browser demo. Job postings and feedback are stored in MongoDB.

## Features

- Word2Vec Skip-gram embeddings with cosine-similarity ranking. The Python recommender falls back to TF-IDF if Gensim cannot load.
- Profile matching across skills, education, experience, role, location, summary, and resume text.
- PDF, DOCX, and TXT resume parsing in Flask and Streamlit; DOCX text is read with Python's built-in ZIP/XML libraries.
- Matched and missing skill explanations, MongoDB-backed feedback, and Precision@K, Recall@K, and F1 evaluation.
- Flask JSON API for job records, recommendations, resume parsing, feedback, and health status.

## MongoDB setup

MongoDB Compass is the desktop viewer. The project connects to a MongoDB Server deployment, which must be running before you start the apps. The default local connection is `mongodb://localhost:27017`.

1. Install and start MongoDB Community Server, then open MongoDB Compass and connect to `mongodb://localhost:27017`.
2. Copy `.env.example` to `.env` in the project folder. The defaults are ready for a local server.
3. Start the Flask app or Streamlit dashboard. The first run creates the `job_recommendation` database and its `jobs` and `feedback` collections. If `jobs` is empty, the app seeds it once from `data/jobs_seed.json`.
4. Refresh Compass. You can view the job documents in `job_recommendation.jobs`; new feedback is saved in `job_recommendation.feedback`.

The recommendation engines load a snapshot when they start. Restart Flask or rerun Streamlit after editing job documents in Compass.

The CSV job dataset has been removed. The JSON file is only a one-time bootstrap for an empty database; the apps read job data from MongoDB. If you already have your own job documents, import them into the `jobs` collection with Compass. Each document needs unique `job_id`, `title`, `company`, `location`, `experience_level`, `education`, `skills`, and `description` fields.

If the old ignored `data/user_feedback.json` file exists, the app imports its entries into MongoDB once and leaves the local file as a backup.

To connect to MongoDB Atlas or another deployment, put its connection URI in your ignored local `.env` file as `MONGODB_URI=...`. Never commit real database credentials.

## Install and run

Python 3.9 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-local.txt
Copy-Item .env.example .env
```

For lightweight API/production installs without Streamlit or Word2Vec, use `pip install -r requirements.txt`.

Start the Flask application (runs via Waitress WSGI when installed):

```powershell
python -u app_flask.py
```

Open `http://127.0.0.1:5000`. The browser demo is at `http://127.0.0.1:5000/browser-demo` and also reads jobs and feedback through the Flask API.

Run the automated test suite:

```powershell
python -m unittest discover -s tests -v
```

Deploy with Docker:

```powershell
docker build -t ai-career-engine .
docker run -p 5000:5000 -e MONGODB_ALLOW_FALLBACK=true ai-career-engine
```

Start the Streamlit dashboard in a separate terminal:

```powershell
streamlit run app_streamlit.py
```

Run the sample evaluation after MongoDB is running and seeded:

```powershell
python evaluate.py
```

## Deploy on Vercel

This repository is pre-configured for Vercel Python serverless deployment:

1. `api/index.py` exposes the Flask `app` instance, and `vercel.json` routes dynamic endpoints (`/`, `/health`, `/api/*`, `/browser-demo`, `/favicon.ico`) to `/api/index` while excluding `public/**`, `tests/**`, and `.venv/**` from the serverless bundle.
2. Root `requirements.txt` contains only lightweight pure-Python runtime dependencies (`flask`, `waitress`, `pypdf`, `defusedxml`, `pymongo`, `python-dotenv`) so Vercel does not hit C-extension compilation errors (`gensim`) or function bundle size limits. When `numpy`, `pandas`, `scikit-learn`, and `gensim` are absent, `src/recommender.py` automatically runs its pure-Python sublinear TF-IDF cosine engine.
3. Static assets (including all 300 3D frames) live under `public/static/` so Vercel's Edge CDN serves `/static/*` directly without inflating the Python function.
4. Optional persistence: set `MONGODB_URI` (for example a MongoDB Atlas SRV connection string) in **Vercel Project Settings -> Environment Variables**. If unset on Vercel, the app skips local `localhost:27017` retries on cold start and falls back cleanly to bundled `data/jobs_seed.json` with ephemeral `/tmp` feedback/resume storage.

## Flask API

- `GET /health` — checks the MongoDB connection and reports the number of loaded jobs.
- `GET /api/jobs` — returns job documents loaded from MongoDB.
- `POST /api/recommend` — accepts a candidate profile as JSON and returns ranked jobs.
- `POST /api/parse_resume` — extracts text and skills from an uploaded PDF, DOCX, or TXT resume.
- `GET /api/feedback?user_id=...` — returns the user's latest votes.
- `POST /api/feedback` — stores a vote in MongoDB and uses it to adjust later recommendations.

## Project structure

```text
.
├── api/
│   └── index.py                  # Vercel WSGI entrypoint exporting Flask app
├── app_flask.py                  # Flask app and JSON API
├── app_streamlit.py              # Streamlit recommendation and evaluation dashboard
├── evaluate.py                   # Sample recommendation evaluation
├── requirements.txt              # Production / Vercel Flask runtime dependencies
├── requirements-local.txt        # Full local dependencies (+ Streamlit, Word2Vec, pandas)
├── vercel.json                   # Vercel routing, cache headers, and bundle exclusions
├── .env.example                  # Local MongoDB connection defaults
├── data/
│   └── jobs_seed.json            # One-time seed for an empty MongoDB collection
├── model/
│   └── word2vec_jobs.model       # Local Word2Vec model; regenerated if needed
├── public/
│   └── static/                   # CSS, JS, images, and 3D frame sequence served at /static/*
├── src/
│   ├── mongo_store.py            # MongoDB jobs/feedback store and pure-Python fallback
│   ├── preprocessing.py          # Text cleaning and resume extraction
│   └── recommender.py            # Word2Vec / sklearn TF-IDF / pure-Python TF-IDF ranking
├── templates/index.html
└── wix_site/
    ├── index.html                # Browser demo served by Flask at /browser-demo
    └── verify_engine.js          # Browser recommender verification helper
```

The repository ignores `.env`, virtual environments, Python caches, and local activity data.

## GitHub

Repository: https://github.com/Gokulgowda06/AI-CAREER-ENGINE
