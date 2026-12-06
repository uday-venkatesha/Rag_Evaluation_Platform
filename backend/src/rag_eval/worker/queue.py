"""
The job queue: how the API hands work to the worker. (Phase 10)

THE RESTAURANT PICTURE
----------------------
    API     = the waiter.  Takes the order, writes a ticket, says "it's coming!"
              (answers in milliseconds, never cooks)
    Redis   = the ticket rail in the kitchen.
    Worker  = the cook.    Takes the next ticket and does the slow work.

An evaluation run takes minutes. If the API did the work itself, the web
request would hang for minutes and probably time out, and a server restart
would lose the work. With a queue, the API answers instantly ("queued"), and
the run survives even if the API restarts.

We use the library `arq`, which keeps the tickets ("jobs") in Redis.
A ticket here is tiny: just the run id. Everything else is in Postgres.
"""

from typing import Any

# The name of the worker function that does the job (see worker/tasks.py).
RUN_EVALUATION_JOB = "run_evaluation"


class JobQueue:
    """
    A thin layer over arq's Redis connection, with only what our API needs.
    (Tests replace it with a fake that just remembers the run ids.)
    """

    def __init__(self, redis: Any) -> None:
        self.redis = redis  # arq's ArqRedis connection pool

    async def enqueue_run(self, run_id: str) -> None:
        """Put a ticket "please run evaluation <run_id>" on the queue."""
        # _job_id: arq refuses a second ticket with the same id while the first one
        # exists, so clicking "start" twice can't run the same evaluation twice.
        await self.redis.enqueue_job(RUN_EVALUATION_JOB, run_id, _job_id=f"run-{run_id}")

    async def is_healthy(self) -> bool:
        """Can we reach Redis?"""
        try:
            return bool(await self.redis.ping())
        except Exception:
            return False
