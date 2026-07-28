import sys
from pathlib import Path
repo = Path(__file__).resolve().parents[1]
backend_root = repo / 'backend'
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

import asyncio
from motor.motor_asyncio import AsyncIOMotorClient
from app.agents.job_matching.agent import match_jobs

async def main():
    client = AsyncIOMotorClient('mongodb://localhost:27017')
    db = client['placement_ai']
    raw = await db.jobs.find({'is_active': True}).to_list(30)
    jobs = [{
        'id': str(j.get('_id')),
        'company': j.get('company'),
        'role': j.get('role'),
        'required_skills': j.get('required_skills', []),
        'min_cgpa': j.get('min_cgpa'),
        'batch_years': j.get('batch_years'),
        'min_experience_months': j.get('min_experience_months', 0),
        'required_certifications': j.get('required_certifications')
    } for j in raw]
    skills = ['Python', 'SQL']
    res = await match_jobs(skills, 80.0, 'Experienced in Python and SQL', 8.0, 2024, 12, ['AWS Certified Developer'], jobs)
    print('analyzed:', res['total_jobs_analyzed'])
    if res['job_matches']:
        print('top:', res['job_matches'][0]['company'], res['job_matches'][0]['match_score'])
    client.close()

if __name__ == '__main__':
    asyncio.run(main())
