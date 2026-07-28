"""
Tests for all 4 agents.
Run: pytest tests/ -v
"""
import pytest
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock


# ─── Agent 1: Resume Analyzer ─────────────────────────────────────────────────

class TestResumeAnalyzer:
    def test_extract_text_from_pdf(self, tmp_path):
        """Test PDF text extraction returns non-empty string"""
        from backend.app.agents.resume_analyzer.agent import extract_text_from_pdf
        # Uses a minimal valid PDF bytes — in real test, use sample resume fixture
        with pytest.raises(Exception):
            extract_text_from_pdf(b"not a pdf")

    @patch("backend.app.agents.resume_analyzer.agent._gemini")
    def test_parse_resume_with_gemini_returns_dict(self, mock_gemini):
        from backend.app.agents.resume_analyzer.agent import parse_resume_with_gemini
        mock_response = MagicMock()
        mock_response.text = '{"candidate_name": "John Doe", "email": "john@example.com", "phone": "9999999999", "cgpa": 8.5, "graduation_year": 2024, "skills": [{"name": "Python", "category": "Programming", "proficiency": "Advanced"}], "education": [], "experience": [], "projects": [], "certifications": []}'
        mock_gemini.generate_content.return_value = mock_response

        result = parse_resume_with_gemini("John Doe Python developer with 8.5 CGPA")
        assert result["candidate_name"] == "John Doe"
        assert len(result["skills"]) == 1
        assert result["skills"][0]["name"] == "Python"

    @patch("backend.app.agents.resume_analyzer.agent._gemini")
    def test_ats_score_returns_0_to_100(self, mock_gemini):
        from backend.app.agents.resume_analyzer.agent import calculate_ats_score
        mock_response = MagicMock()
        mock_response.text = '{"resume_score": 75, "feedback": [{"category": "Skills", "message": "Good skill set", "severity": "info"}]}'
        mock_gemini.generate_content.return_value = mock_response

        result = calculate_ats_score("Sample resume text")
        assert 0 <= result["resume_score"] <= 100
        assert len(result["feedback"]) > 0

    def test_get_resume_embedding_returns_384_dim(self):
        from backend.app.agents.resume_analyzer.agent import get_resume_embedding
        embedding = get_resume_embedding("Python developer with React and Node.js experience")
        assert len(embedding) == 384
        assert all(isinstance(x, float) for x in embedding)


# ─── Agent 2: Skill Gap Analyzer ──────────────────────────────────────────────

class TestSkillGapAnalyzer:
    def test_semantic_match_exact_match(self):
        from backend.app.agents.skill_gap.agent import semantic_match
        candidate = ["Python", "React", "SQL"]
        required = ["Python", "React", "SQL", "Docker"]
        matched, missing = semantic_match(candidate, required)
        assert "Python" in matched or "python" in [m.lower() for m in matched]
        assert len(missing) <= 1  # Docker should be missing

    def test_semantic_match_empty_candidate(self):
        from backend.app.agents.skill_gap.agent import semantic_match
        matched, missing = semantic_match([], ["Python", "SQL"])
        assert matched == []
        assert len(missing) == 2

    def test_gap_percentage_all_missing(self):
        from backend.app.agents.skill_gap.agent import semantic_match
        matched, missing = semantic_match(["HTML"], ["Python", "ML", "TensorFlow", "PyTorch"])
        gap = len(missing) / 4 * 100
        assert gap >= 75  # at least 75% missing

    @patch("backend.app.agents.skill_gap.agent._gemini")
    def test_get_role_requirements_returns_skills_list(self, mock_gemini):
        from backend.app.agents.skill_gap.agent import get_role_requirements
        mock_response = MagicMock()
        mock_response.text = '{"required_skills": ["Python", "SQL", "Machine Learning"], "core_skills": ["Python"], "nice_to_have": ["Docker"]}'
        mock_gemini.generate_content.return_value = mock_response

        result = get_role_requirements("Data Scientist")
        assert "required_skills" in result
        assert len(result["required_skills"]) >= 3


# ─── Agent 3: Roadmap Generator ───────────────────────────────────────────────

class TestRoadmapGenerator:
    def test_duration_estimator_beginner(self):
        from backend.app.agents.roadmap.agent import estimate_duration_weeks
        weeks = estimate_duration_weeks(["Python", "SQL", "ML", "TensorFlow"], 2.0, "beginner")
        assert 2 <= weeks <= 24

    def test_duration_estimator_advanced(self):
        from backend.app.agents.roadmap.agent import estimate_duration_weeks
        weeks = estimate_duration_weeks(["Python", "SQL"], 4.0, "advanced")
        assert weeks < estimate_duration_weeks(["Python", "SQL"], 4.0, "beginner")

    def test_duration_min_2_weeks(self):
        from backend.app.agents.roadmap.agent import estimate_duration_weeks
        weeks = estimate_duration_weeks(["Python"], 10.0, "advanced")
        assert weeks >= 2

    @pytest.mark.asyncio
    async def test_empty_missing_skills_returns_default(self):
        from backend.app.agents.roadmap.agent import generate_roadmap
        result = await generate_roadmap([], "beginner", 2.0, "Software Engineer")
        assert result["duration_weeks"] == 2
        assert result["target_role"] == "Software Engineer"


# ─── Agent 4: Job Matching ────────────────────────────────────────────────────

class TestJobMatchingAgent:
    def test_skill_score_perfect_match(self):
        from backend.app.agents.job_matching.agent import _skill_score
        score, missing = _skill_score(["Python", "SQL", "React"], ["Python", "SQL", "React"])
        assert score >= 90.0
        assert len(missing) == 0

    def test_skill_score_no_candidate(self):
        from backend.app.agents.job_matching.agent import _skill_score
        score, missing = _skill_score([], ["Python", "SQL"])
        assert score == 0.0
        assert len(missing) == 2

    def test_skill_score_falls_back_when_embedder_is_unavailable(self):
        from backend.app.agents.job_matching.agent import _skill_score
        with patch("backend.app.agents.job_matching.agent._embedder.encode", side_effect=RuntimeError("model unavailable")):
            score, missing = _skill_score(["Python"], ["Python", "SQL"])
        assert score >= 50.0
        assert "SQL" in missing

    def test_cgpa_score_above_threshold(self):
        from backend.app.agents.job_matching.agent import _cgpa_score
        assert _cgpa_score(8.5, 7.0) == 100.0

    def test_cgpa_score_below_threshold(self):
        from backend.app.agents.job_matching.agent import _cgpa_score
        score = _cgpa_score(5.5, 7.0)
        assert 0 <= score < 100

    def test_cgpa_score_none_returns_none(self):
        from backend.app.agents.job_matching.agent import _cgpa_score
        assert _cgpa_score(None, 7.0) is None
        assert _cgpa_score(8.0, None) is None

    def test_dynamic_score_skills_only_job(self):
        from backend.app.agents.job_matching.agent import calculate_dynamic_score
        job = {"required_skills": ["Python", "SQL"], "min_cgpa": None, "min_experience_months": None, "required_certifications": None, "batch_years": None}
        result = calculate_dynamic_score(["Python", "SQL", "React"], 75.0, None, None, None, [], job)
        assert 0 <= result["final_score"] <= 100
        assert "skill_score" in result["score_breakdown"]

    def test_dynamic_score_full_criteria_job(self):
        from backend.app.agents.job_matching.agent import calculate_dynamic_score
        job = {"required_skills": ["Python", "ML"], "min_cgpa": 7.0, "min_experience_months": 6, "required_certifications": None, "batch_years": [2024, 2025]}
        result = calculate_dynamic_score(["Python", "ML"], 80.0, 8.0, 2024, 8, [], job)
        assert result["final_score"] > 70  # should score well

    def test_placement_prediction_thresholds(self):
        from backend.app.agents.job_matching.agent import predict_placement
        assert predict_placement(85) == "Highly Likely"
        assert predict_placement(70) == "Likely"
        assert predict_placement(55) == "Possible"
        assert predict_placement(40) == "Unlikely"
        assert predict_placement(20) == "Not Ready"

    @pytest.mark.asyncio
    async def test_match_jobs_returns_sorted_results(self):
        from backend.app.agents.job_matching.agent import match_jobs
        jobs = [
            {"id": 1, "company": "TCS", "role": "SWE", "required_skills": ["Python"], "min_cgpa": None, "min_experience_months": None, "required_certifications": None, "batch_years": None},
            {"id": 2, "company": "Google", "role": "SWE", "required_skills": ["Python", "Go", "Kubernetes"], "min_cgpa": 8.5, "min_experience_months": 12, "required_certifications": None, "batch_years": None},
        ]
        result = await match_jobs(["Python"], 70.0, 7.0, 2024, 0, [], jobs)
        scores = [m["match_score"] for m in result["job_matches"]]
        assert scores == sorted(scores, reverse=True)
        assert result["job_matches"][0]["company"] == "TCS"  # TCS should match better
