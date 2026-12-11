import re
from datetime import datetime, timezone
from pathlib import Path
import streamlit as st
import pandas as pd
from src.recommender import JobRecommender
from src.preprocessing import extract_skills_from_text, extract_text_from_file
from src.mongo_store import MongoJobStore, MongoStoreError

st.set_page_config(
    page_title="AI-Powered Job Recommendation System",
    page_icon="💼",
    layout="wide"
)

@st.cache_resource
def load_mongo_store():
    store = MongoJobStore()
    store.load_jobs()
    return store


@st.cache_resource
def load_recommender():
    return JobRecommender(jobs_df=load_mongo_store().load_jobs())

try:
    mongo_store = load_mongo_store()
    recommender = load_recommender()
except (MongoStoreError, ValueError) as exc:
    st.error(str(exc))
    st.info("Start MongoDB Server, then set MONGODB_URI in your local .env file if you use a non-default connection.")
    st.stop()

st.title("💼 AI-Powered Job Recommendation System")
st.markdown(
    "Semantic job matching powered by **Word2Vec Embeddings**, **Cosine Similarity**, "
    "and **Content-Based + Hybrid Filtering**."
)

tab1, tab2, tab3 = st.tabs(["🔍 Job Recommender", "📊 Evaluation (Precision / Recall)", "📂 Job Dataset"])

with tab1:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Candidate Profile")
        name = st.text_input("Full Name", placeholder="e.g., Gokul M")
        skills = st.text_area(
            "Technical Skills (comma-separated)",
            value="Python, Pandas, NumPy, Matplotlib, Machine Learning, SQL, Streamlit",
            height=100
        )
        education = st.text_input(
            "Qualification / Degree",
            value="B.E in Computer Science and Engineering (Data Science)"
        )
        experience = st.selectbox(
            "Experience Level",
            ["Entry-Level", "Internship", "Mid-Level", "Any"]
        )
        available_locations = ["Any"] + sorted(recommender.jobs_df["location"].dropna().unique().tolist())
        location = st.selectbox(
            "Preferred Location",
            available_locations
        )
        uploaded_resume = st.file_uploader("Upload Resume (Optional: PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
        top_n = st.slider("Number of Recommendations", min_value=1, max_value=10, value=5)

        liked_jobs = st.multiselect(
            "Previously Liked / Applied Jobs (Hybrid Boost)",
            options=recommender.jobs_df["job_id"].tolist(),
            format_func=lambda jid: f"{jid} - {recommender.jobs_df.loc[recommender.jobs_df['job_id']==jid, 'title'].values[0]}"
        )

        search_btn = st.button("Find Matching Jobs", type="primary", use_container_width=True)

    with col2:
        st.subheader("Recommended Roles")
        if search_btn:
            resume_text = ""
            if uploaded_resume is not None:
                try:
                    resume_text = extract_text_from_file(uploaded_resume)
                    resume_key = (uploaded_resume.name, getattr(uploaded_resume, "size", len(resume_text)))
                    if st.session_state.get("last_saved_resume") != resume_key:
                        filename = Path(uploaded_resume.name).name[:200]
                        mongo_store.save_resume({
                            "timestamp": datetime.now(timezone.utc),
                            "user_id": (name or "streamlit-user")[:100],
                            "filename": filename,
                            "file_type": Path(filename).suffix.lower().lstrip("."),
                            "skills": extract_skills_from_text(resume_text, recommender.jobs_df),
                            "summary": re.sub(r"\s+", " ", resume_text).strip()[:350],
                            "text": resume_text[:12000],
                            "char_count": len(resume_text),
                        })
                        st.session_state["last_saved_resume"] = resume_key
                except (ValueError, OSError) as e:
                    st.error(f"Resume parsing error: {e}")

            if not skills.strip() and not resume_text.strip():
                st.warning("Please enter skills or upload a resume to generate recommendations.")
            else:
                recs = recommender.recommend(
                    candidate_skills=skills,
                    education=education,
                    experience_level="" if experience == "Any" else experience,
                    preferred_location=location,
                    resume_text=resume_text,
                    liked_job_ids=liked_jobs,
                    top_n=top_n
                )
                st.session_state["last_recs"] = recs

        if "last_recs" in st.session_state:
            recs = st.session_state["last_recs"]
            if recs.empty:
                st.info("No matching jobs found for the selected profile and location filters.")
            for idx, row in recs.iterrows():
                with st.container(border=True):
                    header_col, score_col = st.columns([4, 1])
                    with header_col:
                        st.markdown(f"### #{idx + 1} {row['title']} — *{row['company']}*")
                        st.caption(f"📍 {row['location']} | 🎓 {row['education']} | 💼 {row['experience_level']}")
                    with score_col:
                        st.metric("Match Score", f"{row['match_percentage']}%")

                    st.write(row["description"])
                    st.markdown(f"**✅ Matched Skills:** `{row['matched_skills']}`")
                    st.markdown(f"**📌 Skills to Upskill:** `{row['missing_skills']}`")
        else:
            st.info("Fill in your profile on the left and click **Find Matching Jobs** to see ranked recommendations.")

with tab2:
    st.subheader("Model Evaluation Metrics (Precision, Recall & F1-Score)")
    st.write(
        "Select the ground-truth relevant Job IDs for your test profile to compute "
        "recommendation quality metrics as outlined in the system architecture."
    )

    if "last_recs" in st.session_state and not st.session_state["last_recs"].empty:
        rec_ids = st.session_state["last_recs"]["job_id"].tolist()
        st.write(f"**Currently Recommended Job IDs:** `{rec_ids}`")

        relevant_ids = st.multiselect(
            "Select Ground-Truth Relevant Job IDs:",
            options=recommender.jobs_df["job_id"].tolist(),
            default=rec_ids[:3],
            format_func=lambda jid: f"{jid} - {recommender.jobs_df.loc[recommender.jobs_df['job_id']==jid, 'title'].values[0]}"
        )

        metrics = recommender.evaluate_recommendations(rec_ids, relevant_ids)
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision@K", f"{metrics['precision'] * 100:.2f}%")
        m2.metric("Recall@K", f"{metrics['recall'] * 100:.2f}%")
        m3.metric("F1-Score", f"{metrics['f1_score'] * 100:.2f}%")
    else:
        st.info("Run a recommendation query in the **Job Recommender** tab first to evaluate results.")

with tab3:
    st.subheader("Available Job Postings Corpus")
    st.dataframe(recommender.jobs_df, use_container_width=True)
