import asyncio
from motor.motor_asyncio import AsyncIOMotorClient
from app.agents.job_matching.agent import match_jobs

async def main():
    client = AsyncIOMotorClient('mongodb://localhost:27017')
    db = client['placement_ai']
    jobs = await db.jobs.find({'is_active': True}).to_list(30)
    skills = ['Python', 'SQL']
    res = await match_jobs(skills, 80.0, 'Experienced in Python and SQL', 8.0, 2024, 12, ['AWS Certified Developer'], jobs)
    print('analyzed:', res['total_jobs_analyzed'])
    if res['job_matches']:
        print('top:', res['job_matches'][0]['company'], res['job_matches'][0]['match_score'])
    client.close()

if __name__ == '__main__':
    asyncio.run(main())
