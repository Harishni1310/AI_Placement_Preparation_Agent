"""
Database seeder: populates jobs collection in MongoDB.
Run from project root: uv run python database/seed.py
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from sentence_transformers import SentenceTransformer
from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

_embedder = SentenceTransformer("all-MiniLM-L6-v2")

JOBS_DATA = [
    {"company": "Infosys", "role": "Software Engineer", "required_skills": ["java", "python", "dsa", "dbms", "git", "docker", "system design"], "min_cgpa": 6.5, "tier": "Tier 2"},
    {"company": "Infosys", "role": "Full Stack Developer", "required_skills": ["react", "node.js", "mongodb", "javascript", "express", "docker"], "min_cgpa": 6.5, "tier": "Tier 2"},
    {"company": "Zoho", "role": "Software Developer", "required_skills": ["java", "dsa", "oop", "dbms", "git", "linux"], "min_cgpa": 7.0, "tier": "Tier 2"},
    {"company": "Freshworks", "role": "Backend Developer", "required_skills": ["node.js", "express", "mongodb", "postgresql", "redis", "docker"], "min_cgpa": 7.0, "tier": "Tier 2"},
    {"company": "TCS", "role": "System Engineer", "required_skills": ["java", "sql", "oop", "dbms", "git"], "min_cgpa": 6.0, "tier": "Tier 2"},
    {"company": "Accenture", "role": "Associate Software Engineer", "required_skills": ["java", "python", "sql", "dsa", "oop"], "min_cgpa": 6.0, "tier": "Tier 3"},
    {"company": "Wipro", "role": "Data Analyst", "required_skills": ["python", "sql", "excel", "power bi", "pandas"], "min_cgpa": 6.0, "tier": "Tier 3"},
    {"company": "Cognizant", "role": "Programmer Analyst", "required_skills": ["java", "sql", "dsa", "dbms", "oop"], "min_cgpa": 6.0, "tier": "Tier 3"},
    {"company": "HCL", "role": "QA Engineer", "required_skills": ["selenium", "testing", "sql", "automation", "jira"], "min_cgpa": 5.5, "tier": "Tier 3"},
    {"company": "Capgemini", "role": "Java Developer", "required_skills": ["java", "spring boot", "mysql", "git", "maven"], "min_cgpa": 6.0, "tier": "Tier 3"},
    {"company": "Amazon", "role": "Cloud Engineer", "required_skills": ["aws", "docker", "kubernetes", "linux", "terraform"], "min_cgpa": 7.5, "tier": "Tier 1"},
    {"company": "Google", "role": "Cloud Associate", "required_skills": ["gcp", "docker", "kubernetes", "linux"], "min_cgpa": 8.0, "tier": "Tier 1"},
    {"company": "NVIDIA", "role": "AI Engineer", "required_skills": ["python", "machine learning", "tensorflow", "pytorch", "nlp"], "min_cgpa": 8.0, "tier": "Tier 1"},
    {"company": "OpenAI", "role": "ML Engineer", "required_skills": ["python", "llm", "deep learning", "pytorch", "transformers"], "min_cgpa": 8.5, "tier": "Tier 1"},
    {"company": "IBM", "role": "Data Scientist", "required_skills": ["python", "pandas", "statistics", "machine learning"], "min_cgpa": 7.0, "tier": "Tier 2"},
    {"company": "Cisco", "role": "Network Engineer", "required_skills": ["networking", "ccna", "routing", "switching"], "min_cgpa": 6.5, "tier": "Tier 2"},
    {"company": "Palo Alto", "role": "Cyber Security Analyst", "required_skills": ["ceh", "ethical hacking", "network security"], "min_cgpa": 7.0, "tier": "Tier 2"},
    {"company": "Adobe", "role": "UI UX Designer", "required_skills": ["figma", "wireframing", "prototyping", "ux"], "min_cgpa": 7.0, "tier": "Tier 1"},
    {"company": "Oracle", "role": "Database Developer", "required_skills": ["sql", "mysql", "postgresql", "dbms"], "min_cgpa": 6.5, "tier": "Tier 2"},
    {"company": "PayPal", "role": "Full Stack Engineer", "required_skills": ["react", "node.js", "mongodb", "typescript", "docker"], "min_cgpa": 7.5, "tier": "Tier 1"},
    {"company": "Razorpay", "role": "Backend Engineer", "required_skills": ["node.js", "postgresql", "redis", "docker"], "min_cgpa": 7.5, "tier": "Tier 1"},
    {"company": "Flipkart", "role": "Software Engineer", "required_skills": ["java", "dsa", "system design", "microservices"], "min_cgpa": 7.5, "tier": "Tier 1"},
    {"company": "Swiggy", "role": "SDE Intern", "required_skills": ["java", "dsa", "oop", "git"], "min_cgpa": 6.5, "tier": "Tier 2"},
    {"company": "Zomato", "role": "Web Developer", "required_skills": ["html", "css", "javascript", "react"], "min_cgpa": 6.5, "tier": "Tier 2"},
    {"company": "SAP", "role": "Associate Developer", "required_skills": ["java", "sql", "oop", "spring boot"], "min_cgpa": 6.5, "tier": "Tier 2"},
]


async def seed():
    client = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client[settings.MONGODB_DB]

    await db.jobs.delete_many({})  # clear existing

    docs = []
    for job_data in JOBS_DATA:
        role_text = f"{job_data['company']} {job_data['role']} {' '.join(job_data['required_skills'])}"
        embedding = _embedder.encode(role_text).tolist()
        docs.append({
            "company": job_data["company"],
            "role": job_data["role"],
            "required_skills": job_data["required_skills"],
            "min_cgpa": job_data.get("min_cgpa"),
            "min_experience_months": job_data.get("min_experience_months", 0),
            "tier": job_data.get("tier", "Tier 3"),
            "batch_years": None,
            "required_certifications": None,
            "is_active": True,
            "embedding": embedding,
        })

    await db.jobs.insert_many(docs)
    print(f"✅ Seeded {len(docs)} jobs into MongoDB.")
    client.close()


if __name__ == "__main__":
    asyncio.run(seed())
