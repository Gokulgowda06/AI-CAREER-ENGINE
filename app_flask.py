import atexit
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.middleware.proxy_fix import ProxyFix

try:
    from waitress import serve
except ImportError:
    serve = None

from src.mongo_store import MongoJobStore, MongoStoreError
from src.preprocessing import extract_skills_from_text, extract_text_from_file
from src.recommender import JobRecommender


PROJECT_DIR = Path(__file__).resolve().parent
MAX_TOP_N = 30
MAX_LIKED_IDS = 50
ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt"}
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
URI_CREDS_RE = re.compile(r"(mongodb(?:\+srv)?://)([^/@\s]+@)", re.IGNORECASE)

log_level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
logging.basicConfig(
    level=getattr(logging, log_level_name, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_career_engine")

STATIC_DIR = (
    PROJECT_DIR / "public" / "static"
    if (PROJECT_DIR / "public" / "static").is_dir()
    else PROJECT_DIR / "static"
)

app = Flask(
    __name__,
    template_folder=str(PROJECT_DIR / "templates"),
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 86400

if os.getenv("TRUST_PROXY", "false").strip().lower() in {"1", "true", "yes"}:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

mongo_store = None
recommender = None
database_error = None


def sanitize_public_error(message: str) -> str:
    """Redact credentials if an underlying connection URI appears in an error."""
    return URI_CREDS_RE.sub(r"\1***@", str(message or ""))


try:
    mongo_store = MongoJobStore()
    atexit.register(mongo_store.close)
    recommender = JobRecommender(jobs_df=mongo_store.load_jobs())
    storage_mode = "local_json_fallback" if getattr(mongo_store, "using_fallback", False) else "mongodb"
    logger.info(
        "Initialized recommender backend=%s jobs=%d storage=%s",
        recommender.model_backend,
        len(recommender.jobs_df),
        storage_mode,
    )
except (MongoStoreError, ValueError) as exc:
    database_error = sanitize_public_error(str(exc))
    logger.error("Startup initialization failed: %s", database_error)


def clean_text(value, max_len: int, allow_newlines: bool = False) -> str:
    text = str(value or "")
    text = CONTROL_CHARS_RE.sub("", text)
    if not allow_newlines:
        text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return text.strip()[:max_len]


def sanitize_user_id(value) -> str:
    return clean_text(value, 100)


def sanitize_filename(raw_name: str) -> str:
    leaf = str(raw_name or "").replace("\\", "/").split("/")[-1]
    leaf = CONTROL_CHARS_RE.sub("", leaf).strip()
    leaf = re.sub(r"[^A-Za-z0-9._\- ]+", "_", leaf)
    return leaf[:200] or "resume"


@app.after_request
def apply_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")

    script_policy = "script-src 'self' 'unsafe-inline'" if request.path == "/browser-demo" else "script-src 'self'"
    style_policy = (
        "style-src 'self' 'unsafe-inline'"
        if request.path == "/browser-demo"
        else "style-src 'self' https://fonts.googleapis.com"
    )
    response.headers.setdefault(
        "Content-Security-Policy",
        f"default-src 'self'; {script_policy}; {style_policy}; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'self'; "
        "object-src 'none'; "
        "base-uri 'self'",
    )

    if request.path.startswith("/api/") or request.path == "/health":
        response.headers["Cache-Control"] = "no-store"
    elif request.path.startswith("/static/frames/") or (
        request.path.startswith("/static/") and request.args.get("v")
    ):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response


@app.errorhandler(413)
def handle_payload_too_large(_exc):
    return jsonify({"error": "Uploaded file exceeds the 5 MB limit."}), 413


@app.errorhandler(404)
def handle_not_found(_exc):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return "Not Found", 404


@app.errorhandler(405)
def handle_method_not_allowed(_exc):
    if request.path.startswith("/api/"):
        return jsonify({"error": "HTTP method not allowed for this endpoint."}), 405
    return "Method Not Allowed", 405


@app.errorhandler(Exception)
def handle_unexpected_error(exc):
    logger.exception("Unhandled error on %s", request.path, exc_info=exc)
    if request.path.startswith("/api/") or request.path == "/health":
        return jsonify({"error": "An unexpected internal error occurred."}), 500
    return "Internal Server Error", 500


def liked_jobs_for_user(user_id: str) -> list[int]:
    """Use the user's latest relevant/not-relevant vote as a recommendation signal."""
    if mongo_store is None:
        return []
    return mongo_store.liked_job_ids_for_user(user_id)


def database_unavailable_response():
    return jsonify({"error": database_error or "MongoDB is unavailable. Check the database connection."}), 503


def parse_top_n(value) -> int:
    try:
        return max(1, min(int(value), MAX_TOP_N))
    except (TypeError, ValueError):
        return 5


def skill_list(value: str) -> list[str]:
    if not value or value == "Semantic match" or value == "None":
        return []
    return [skill.strip() for skill in value.split(",") if skill.strip()]


def recommendation_payload(recommendations) -> list[dict]:
    results = []
    for _, row in recommendations.iterrows():
        score = float(row["match_percentage"]) / 100.0
        results.append({
            "job_id": int(row["job_id"]),
            "title": str(row["title"]),
            "company": str(row["company"]),
            "location": str(row["location"]),
            "experience": str(row["experience_level"]),
            "experience_level": str(row["experience_level"]),
            "education": str(row["education"]),
            "score": score,
            "cosine": round(float(row["similarity_score"]), 4),
            "match_percentage": float(row["match_percentage"]),
            "matched": skill_list(str(row["matched_skills"])),
            "related": [],
            "missing": skill_list(str(row["missing_skills"])),
            "matched_skills": str(row["matched_skills"]),
            "missing_skills": str(row["missing_skills"]),
            "description": str(row["description"]),
        })
    return results


@app.route("/", methods=["GET"])
def index():
    if recommender is None:
        return render_template(
            "index.html",
            n_jobs=0,
            backend="MongoDB unavailable",
            locations=[],
            database_error=database_error,
        )
    locations = sorted(recommender.jobs_df["location"].dropna().unique().tolist())
    return render_template(
        "index.html",
        n_jobs=len(recommender.jobs_df),
        backend=recommender.model_backend,
        locations=locations,
        database_error=None,
    )


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return send_from_directory(
        str(STATIC_DIR / "images"),
        "favicon.svg",
        mimetype="image/svg+xml",
    )


@app.route("/browser-demo", methods=["GET"])
def browser_demo():
    return send_from_directory(str(PROJECT_DIR / "wix_site"), "index.html")


@app.route("/health", methods=["GET"])
def health():
    if recommender is None or mongo_store is None:
        return jsonify({
            "status": "unavailable",
            "database": "mongodb",
            "error": database_error or "MongoDB is unavailable. Check the database connection.",
        }), 503
    try:
        mongo_store.ping()
    except MongoStoreError as exc:
        return jsonify({"status": "unavailable", "database": "mongodb", "error": sanitize_public_error(str(exc))}), 503
    return jsonify({
        "status": "ok",
        "database": "local_json_fallback" if getattr(mongo_store, "using_fallback", False) else "connected",
        "model_backend": recommender.model_backend,
        "jobs_loaded": len(recommender.jobs_df),
    })


@app.route("/api/jobs", methods=["GET"])
def api_jobs():
    if recommender is None:
        return database_unavailable_response()
    jobs = []
    for _, row in recommender.jobs_df.iterrows():
        job = {column: str(row[column]) for column in recommender.jobs_df.columns}
        job["job_id"] = int(row["job_id"])
        jobs.append(job)
    return jsonify({"count": len(jobs), "jobs": jobs})


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    if recommender is None:
        return database_unavailable_response()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send the profile as a JSON object."}), 400

    skills = clean_text(payload.get("skills"), 2000)
    resume_text = clean_text(payload.get("resume_text"), 12000, allow_newlines=True)
    if not skills and not resume_text:
        return jsonify({"error": "Enter at least one skill or upload a resume."}), 400

    user_id = sanitize_user_id(payload.get("user_id"))
    experience = clean_text(payload.get("experience_level", payload.get("experience", "")), 100)
    if experience.lower() == "any":
        experience = ""

    raw_liked = payload.get("liked_job_ids")
    try:
        if raw_liked is None:
            liked_job_ids = liked_jobs_for_user(user_id) if user_id else []
        elif isinstance(raw_liked, list):
            valid_job_ids = set(recommender.jobs_df["job_id"].astype(int).tolist())
            liked_job_ids = []
            for job_id in raw_liked[:MAX_LIKED_IDS]:
                if isinstance(job_id, bool):
                    continue
                if isinstance(job_id, int) or (isinstance(job_id, str) and job_id.isdigit()):
                    parsed_id = int(job_id)
                    if parsed_id in valid_job_ids:
                        liked_job_ids.append(parsed_id)
        else:
            return jsonify({"error": "liked_job_ids must be a list of job IDs."}), 400
    except MongoStoreError as exc:
        return jsonify({"error": sanitize_public_error(str(exc))}), 503

    try:
        recommendations = recommender.recommend(
            candidate_skills=skills,
            education=clean_text(payload.get("education"), 300),
            experience_level=experience,
            preferred_location=clean_text(payload.get("location", "Any") or "Any", 120) or "Any",
            resume_text=resume_text,
            liked_job_ids=liked_job_ids,
            top_n=parse_top_n(payload.get("top_n", 5)),
            desired_role=clean_text(payload.get("desired_role"), 200),
            profile_summary=clean_text(payload.get("summary"), 2000, allow_newlines=True),
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Could not generate recommendations: {exc}"}), 400

    results = recommendation_payload(recommendations)
    # Keep the original API key for clients that already use app_flask.py.
    return jsonify({"results": results, "recommendations": results})


@app.route("/api/parse_resume", methods=["POST"])
def api_parse_resume():
    if recommender is None or mongo_store is None:
        return database_unavailable_response()
    resume = request.files.get("resume")
    if resume is None or not resume.filename:
        return jsonify({"error": "Choose a PDF, DOCX, or TXT resume file."}), 400

    filename = sanitize_filename(resume.filename)
    file_ext = Path(filename).suffix.lower()
    if file_ext not in ALLOWED_RESUME_EXTENSIONS:
        return jsonify({"error": "Unsupported file format. Please upload a PDF, DOCX, or TXT file."}), 400

    try:
        text = extract_text_from_file(resume)
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400

    found_skills = extract_skills_from_text(text, recommender.jobs_df)
    summary = re.sub(r"\s+", " ", text).strip()[:350]
    extracted_text = text[:12000]
    user_id = sanitize_user_id(request.form.get("user_id"))
    file_type = file_ext.lstrip(".")

    resume_record = {
        "timestamp": datetime.now(timezone.utc),
        "user_id": user_id,
        "filename": filename,
        "file_type": file_type,
        "skills": found_skills,
        "summary": summary,
        "text": extracted_text,
        "char_count": len(text),
    }
    try:
        resume_id = mongo_store.save_resume(resume_record)
    except MongoStoreError as exc:
        return jsonify({"error": sanitize_public_error(str(exc))}), 503

    return jsonify({
        "resume_id": resume_id,
        "stored": True,
        "storage": "local_json_fallback" if getattr(mongo_store, "using_fallback", False) else "mongodb",
        "filename": filename,
        "text": extracted_text,
        "summary": summary,
        "skills": found_skills,
    })


@app.route("/api/resumes", methods=["GET"])
def api_resumes():
    if recommender is None or mongo_store is None:
        return database_unavailable_response()
    user_id = sanitize_user_id(request.args.get("user_id"))
    if not user_id:
        return jsonify({"error": "A valid user_id query parameter is required."}), 400
    try:
        resumes = mongo_store.list_resumes(user_id=user_id)
    except MongoStoreError as exc:
        return jsonify({"error": sanitize_public_error(str(exc))}), 503
    return jsonify({"count": len(resumes), "resumes": resumes})


@app.route("/api/feedback", methods=["GET", "POST"])
def api_feedback():
    if recommender is None or mongo_store is None:
        return database_unavailable_response()
    if request.method == "GET":
        user_id = sanitize_user_id(request.args.get("user_id"))
        try:
            return jsonify({"votes": mongo_store.latest_votes_for_user(user_id)})
        except MongoStoreError as exc:
            return jsonify({"error": sanitize_public_error(str(exc))}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send feedback as a JSON object."}), 400

    raw_job_id = payload.get("job_id")
    if isinstance(raw_job_id, bool):
        return jsonify({"error": "A valid job ID is required."}), 400
    try:
        job_id = int(raw_job_id)
    except (TypeError, ValueError):
        return jsonify({"error": "A valid job ID is required."}), 400
    valid_job_ids = set(recommender.jobs_df["job_id"].astype(int).tolist())
    if job_id not in valid_job_ids:
        return jsonify({"error": "That job is not in the current dataset."}), 404

    label = clean_text(payload.get("label"), 20).lower()
    if label:
        if label not in {"like", "dislike"}:
            return jsonify({"error": "Feedback label must be 'like' or 'dislike'."}), 400
        relevant = label == "like"
    else:
        raw_relevant = payload.get("relevant", True)
        if not isinstance(raw_relevant, bool):
            return jsonify({"error": "Feedback 'relevant' must be a boolean."}), 400
        relevant = raw_relevant

    entry = {
        "timestamp": datetime.now(timezone.utc),
        "user_id": sanitize_user_id(payload.get("user_id")),
        "job_id": job_id,
        "job_title": clean_text(payload.get("job_title"), 200),
        "relevant": relevant,
    }
    try:
        mongo_store.save_feedback(entry)
    except MongoStoreError as exc:
        return jsonify({"error": sanitize_public_error(str(exc))}), 503
    return jsonify({"status": "success", "message": "Feedback saved."})


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("PORT", "5000"))
    except ValueError:
        port = 5000
    try:
        threads = max(1, min(int(os.getenv("WAITRESS_THREADS", "8")), 64))
    except ValueError:
        threads = 8

    if serve is not None:
        logger.info("Serving AI Career Engine (Waitress WSGI) on http://%s:%d", host, port)
        serve(
            app,
            host=host,
            port=port,
            threads=threads,
            ident="AI-Career-Engine",
            channel_timeout=60,
        )
    else:
        app.run(host=host, port=port, debug=False)
