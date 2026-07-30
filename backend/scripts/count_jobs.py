import asyncio
from motor.motor_asyncio import AsyncIOMotorClient

async def main():
    client = AsyncIOMotorClient('mongodb://localhost:27017')
    db = client['placement_ai']
    cnt = await db.jobs.count_documents({'is_active': True})
    print('active_jobs:', cnt)
    client.close()

if __name__ == '__main__':
    asyncio.run(main())
