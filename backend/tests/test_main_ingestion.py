import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

from fastapi import BackgroundTasks

import main


def _github_repo(repo_id: int = 1, name: str = "mine") -> dict:
    return {
        "github_repo_id": repo_id,
        "name": name,
        "owner": "me",
        "url": f"https://github.com/me/{name}",
        "default_branch": "main",
        "private": False,
    }


class IngestionRouteTests(unittest.TestCase):
    def test_index_route_persists_job_before_scheduling_background_work(self):
        background = BackgroundTasks()
        with (
            patch.object(main, "owned_repo", return_value={"id": "repo"}),
            patch.object(
                main.db, "get_github_account", return_value={"access_token": "user-token"}
            ),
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


class RepositorySyncTests(unittest.TestCase):
    def test_sync_lists_repositories_with_the_users_own_token(self):
        with (
            patch.object(
                main.db, "get_github_account", return_value={"access_token": "user-token"}
            ),
            patch.object(
                main.gh, "list_user_repositories", return_value=[_github_repo()]
            ) as user_repos,
            patch.object(main.gh, "list_installation_repositories") as installation,
            patch.object(
                main.db, "upsert_repository", side_effect=lambda **kwargs: kwargs
            ) as upsert,
            patch.object(main.db, "prune_repositories", return_value=0) as prune,
        ):
            result = main.sync_repos({"id": "user-1"})

        user_repos.assert_called_once_with("user-token")
        installation.assert_not_called()
        self.assertEqual(result["source"], "user")
        self.assertEqual(result["count"], 1)
        self.assertEqual(upsert.call_args.kwargs["user_id"], "user-1")
        # Only the repos this user owns stay in the list.
        prune.assert_called_once_with("user-1", [1])

    def test_sync_refuses_without_a_user_token_by_default(self):
        from fastapi import HTTPException

        with (
            patch.object(main, "ALLOW_INSTALLATION_FALLBACK", False),
            patch.object(main.db, "get_github_account", return_value=None),
            patch.object(main.gh, "list_user_repositories") as user_repos,
            patch.object(main.gh, "list_installation_repositories") as installation,
            patch.object(main.db, "upsert_repository") as upsert,
        ):
            with self.assertRaises(HTTPException) as caught:
                main.sync_repos({"id": "user-1"})

        self.assertEqual(caught.exception.status_code, 403)
        # The UI shows its "Reconnect GitHub" prompt off this header.
        self.assertEqual(caught.exception.headers["X-GitHub-Reconnect"], "1")
        user_repos.assert_not_called()
        installation.assert_not_called()
        upsert.assert_not_called()

    def test_sync_flags_a_revoked_github_token_for_reconnect(self):
        from fastapi import HTTPException

        with (
            patch.object(main.db, "get_github_account", return_value={"access_token": "stale"}),
            patch.object(
                main.gh,
                "list_user_repositories",
                side_effect=RuntimeError("GitHub API GET /user/repos failed (401): Bad credentials"),
            ),
            patch.object(main.db, "upsert_repository") as upsert,
        ):
            with self.assertRaises(HTTPException) as caught:
                main.sync_repos({"id": "user-1"})

        self.assertEqual(caught.exception.status_code, 401)
        self.assertEqual(caught.exception.headers["X-GitHub-Reconnect"], "1")
        upsert.assert_not_called()

    def test_index_refuses_without_a_user_token_by_default(self):
        from fastapi import HTTPException

        background = BackgroundTasks()
        with (
            patch.object(main, "ALLOW_INSTALLATION_FALLBACK", False),
            patch.object(main, "owned_repo", return_value={"id": "repo"}),
            patch.object(main.db, "get_github_account", return_value=None),
            patch.object(main.db, "create_ingestion_job") as create_job,
        ):
            with self.assertRaises(HTTPException) as caught:
                main.index_repo("repo", background, {"id": "user-1"})

        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(caught.exception.headers["X-GitHub-Reconnect"], "1")
        create_job.assert_not_called()
        self.assertEqual(background.tasks, [])

    def test_sync_falls_back_to_the_app_installation_when_opted_in(self):
        with (
            patch.object(main, "ALLOW_INSTALLATION_FALLBACK", True),
            patch.object(main.db, "get_github_account", return_value=None),
            patch.object(main.gh, "list_user_repositories") as user_repos,
            patch.object(
                main.gh,
                "list_installation_repositories",
                return_value=[_github_repo(2, "shared")],
            ) as installation,
            patch.object(
                main.db, "upsert_repository", side_effect=lambda **kwargs: kwargs
            ),
            patch.object(main.db, "prune_repositories") as prune,
        ):
            result = main.sync_repos({"id": "user-1"})

        user_repos.assert_not_called()
        installation.assert_called_once_with()
        self.assertEqual(result["source"], "app_installation")
        self.assertEqual(result["count"], 1)
        # The shared installation list must never delete a user's own rows.
        prune.assert_not_called()


class GitHubLinkTests(unittest.TestCase):
    def test_link_stores_the_users_own_github_token(self):
        with (
            patch.object(
                main.gh,
                "get_authenticated_user",
                return_value={"id": 42, "login": "octocat"},
            ) as lookup,
            patch.object(
                main.db,
                "adopt_github_account",
                return_value={"github_username": "octocat"},
            ) as adopt,
        ):
            result = main.link_github_account(
                main.GitHubLinkRequest(access_token="gho_1234567890abcdef"),
                {"id": "user-1"},
            )

        lookup.assert_called_once_with("gho_1234567890abcdef")
        self.assertEqual(adopt.call_args.kwargs["user_id"], "user-1")
        self.assertEqual(
            adopt.call_args.kwargs["access_token"], "gho_1234567890abcdef"
        )
        self.assertEqual(result, {"linked": True, "github_username": "octocat"})

    def test_link_refuses_a_github_account_owned_by_someone_else(self):
        from fastapi import HTTPException

        with (
            patch.object(
                main.gh,
                "get_authenticated_user",
                return_value={"id": 42, "login": "octocat"},
            ),
            patch.object(main.db, "adopt_github_account", return_value=None),
        ):
            with self.assertRaises(HTTPException) as caught:
                main.link_github_account(
                    main.GitHubLinkRequest(access_token="gho_1234567890abcdef"),
                    {"id": "user-1"},
                )

        self.assertEqual(caught.exception.status_code, 409)

    def test_me_never_returns_stored_tokens(self):
        with (
            patch.object(main.db, "get_profile", return_value={"id": "user-1"}),
            patch.object(
                main.db,
                "get_github_account",
                return_value={
                    "github_user_id": 42,
                    "github_username": "octocat",
                    "connected_at": "2024-01-01T00:00:00Z",
                    "access_token": "gho_secret",
                    "refresh_token": "ghr_secret",
                },
            ),
        ):
            result = main.me({"id": "user-1", "provider": "supabase"})

        self.assertNotIn("access_token", result["github"])
        self.assertNotIn("refresh_token", result["github"])
        self.assertTrue(result["github"]["has_repository_token"])


if __name__ == "__main__":
    unittest.main()
