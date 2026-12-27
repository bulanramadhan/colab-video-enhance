"""Unit tests for the persistent SQLite job queue."""
import json
import tempfile
import unittest
from pathlib import Path

import job_store


class JobStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_db = job_store._DB_PATH
        self.old_backup = job_store._BACKUP_PATH
        root = Path(self.temp.name)
        job_store._DB_PATH = root / "local" / "jobs.sqlite3"
        job_store._BACKUP_PATH = root / "drive" / "jobs.sqlite3"
        job_store.initialize()

    def tearDown(self):
        job_store._DB_PATH = self.old_db
        job_store._BACKUP_PATH = self.old_backup
        self.temp.cleanup()

    def test_fifo_claim_and_persisted_arguments(self):
        first = job_store.enqueue("one.mp4", ("one.mp4", "Cepat", 720))
        second = job_store.enqueue("two.mp4", ("two.mp4", "Bagus", 1080))
        claimed = job_store.claim_next()
        self.assertEqual(claimed["job_id"], first)
        self.assertEqual(json.loads(claimed["args_json"]), ["one.mp4", "Cepat", 720])
        self.assertEqual(claimed["status"], "running")
        rows = {row["job_id"]: row for row in job_store.list_jobs()}
        self.assertEqual(rows[second]["status"], "queued")

    def test_reorder_remove_and_retry(self):
        first = job_store.enqueue("one.mp4", ())
        second = job_store.enqueue("two.mp4", ())
        self.assertTrue(job_store.reorder(second, -1))
        self.assertEqual(job_store.claim_next()["job_id"], second)
        job_store.update_job(second, status="failed", error="test failure")
        self.assertTrue(job_store.retry(second))
        self.assertEqual(job_store.claim_next()["job_id"], first)
        self.assertTrue(job_store.remove_queued(second))
        self.assertFalse(job_store.remove_queued(first))

    def test_queued_jobs_get_unique_output_suffixes(self):
        first = job_store.enqueue("same.mp4", ("same.mp4", {"output": {"suffix": "_enhanced"}}))
        second = job_store.enqueue("same.mp4", ("same.mp4", {"output": {"suffix": "_enhanced"}}))
        rows = {row["job_id"]: row for row in job_store.list_jobs()}
        first_args = json.loads(rows[first]["args_json"])
        second_args = json.loads(rows[second]["args_json"])
        self.assertNotEqual(first_args[-1]["output"]["suffix"], second_args[-1]["output"]["suffix"])
        self.assertIn(first, first_args[-1]["output"]["suffix"])
        self.assertIn(second, second_args[-1]["output"]["suffix"])

    def test_pause_state_persists(self):
        self.assertFalse(job_store.is_queue_paused())
        job_store.set_queue_paused(True)
        self.assertTrue(job_store.is_queue_paused())
        job_store.set_queue_paused(False)
        self.assertFalse(job_store.is_queue_paused())

    def test_drive_backup_restores_local_database(self):
        job_id = job_store.enqueue("restore-me.mp4", ())
        self.assertTrue(job_store._BACKUP_PATH.is_file())
        job_store._DB_PATH.unlink()
        job_store._DB_PATH.with_name(job_store._DB_PATH.name + "-wal").unlink(missing_ok=True)
        job_store._DB_PATH.with_name(job_store._DB_PATH.name + "-shm").unlink(missing_ok=True)
        job_store.initialize()
        restored = {row["job_id"]: row for row in job_store.list_jobs()}
        self.assertIn(job_id, restored)
        self.assertEqual(restored[job_id]["source"], "restore-me.mp4")


if __name__ == "__main__":
    unittest.main()
