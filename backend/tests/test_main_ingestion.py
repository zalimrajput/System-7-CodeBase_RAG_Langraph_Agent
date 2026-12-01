import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

from fastapi import BackgroundTasks

import main


class IngestionRouteTests(unittest.TestCase):
    def test_index_route_persists_job_before_scheduling_background_work(self):
        background = BackgroundTasks()
        with (
            patch.object(main, "owned_repo", return_value={"id": "repo"}),
            patch.object(main.db, "create_ingestion_job", return_value="job-123") as create_job,
        ):
            result = main.index_repo("repo", background, {"id": "user"})

        self.assertEqual(
            result,
            {"status": "started", "repo_id": "repo", "job_id": "job-123"},
        )
        create_job.assert_called_once_with("repo")
        self.assertEqual(background.tasks[0].func, main._safe_index)
        self.assertEqual(background.tasks[0].args, ("repo", "job-123"))


if __name__ == "__main__":
    unittest.main()
