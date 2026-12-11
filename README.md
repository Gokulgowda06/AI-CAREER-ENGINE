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
pip install -r requirements.txt
Copy-Item .env.example .env
```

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
├── app_flask.py                  # Flask app and JSON API
├── app_streamlit.py              # Streamlit recommendation and evaluation dashboard
├── evaluate.py                   # Sample recommendation evaluation
├── index (1).html                # Browser UI for the Flask API
├── requirements.txt
├── .env.example                  # Local MongoDB connection defaults
├── data/
│   └── jobs_seed.json            # One-time seed for an empty MongoDB collection
├── model/
│   └── word2vec_jobs.model       # Included trained model; can be regenerated
├── src/
│   ├── mongo_store.py            # MongoDB jobs and feedback persistence
│   ├── preprocessing.py          # Text cleaning and resume extraction
│   └── recommender.py             # Model, similarity ranking, and evaluation metrics
├── static/css/style.css
├── templates/index.html
└── wix_site/
    ├── index.html                # Browser demo served by Flask at /browser-demo
    └── verify_engine.js          # Browser recommender verification helper
```

The repository ignores `.env`, virtual environments, Python caches, and local activity data.

## GitHub

Repository: https://github.com/Gokulgowda06/AI-Job-Recommendation-System
