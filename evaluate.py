from src.recommender import JobRecommender

def run_sample_evaluation():
    recommender = JobRecommender()

    sample_skills = "Python, Pandas, NumPy, Matplotlib, Machine Learning, SQL, Data Visualization"
    recommendations = recommender.recommend(
        candidate_skills=sample_skills,
        education="B.E in Computer Science (Data Science)",
        experience_level="Entry-Level",
        top_n=5
    )

    print("=== Top 5 Recommended Jobs (Word2Vec + Cosine Similarity) ===")
    print(recommendations[["job_id", "title", "company", "match_percentage", "matched_skills"]])

    # Ground-truth relevant job IDs for a Data Science / Python fresher profile
    ground_truth_relevant_ids = [101, 103, 105, 108, 111]
    recommended_ids = recommendations["job_id"].tolist()

    metrics = recommender.evaluate_recommendations(recommended_ids, ground_truth_relevant_ids)
    print("\n=== Evaluation Metrics ===")
    print(f"Precision@5 : {metrics['precision']:.4f}")
    print(f"Recall@5    : {metrics['recall']:.4f}")
    print(f"F1-Score    : {metrics['f1_score']:.4f}")

if __name__ == "__main__":
    run_sample_evaluation()
