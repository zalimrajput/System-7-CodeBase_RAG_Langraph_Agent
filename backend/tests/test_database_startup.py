import queue
import unittest
from unittest.mock import patch

import psycopg2

import app


class DatabaseStartupTests(unittest.TestCase):
    def test_prewarm_does_not_abort_startup_when_database_is_unreachable(self):
        with (
            patch.object(app, "_POOL", queue.LifoQueue(maxsize=10)),
            patch.object(app, "_connect", side_effect=psycopg2.OperationalError("DNS unavailable")),
            self.assertLogs("app", level="WARNING") as logs,
        ):
            opened = app.prewarm(4)

        self.assertEqual(opened, 0)
        self.assertIn("server will start", logs.output[0])


if __name__ == "__main__":
    unittest.main()
