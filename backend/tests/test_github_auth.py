import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

import github_auth


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def json(self):
        return self._payload


def _repo(repo_id: int, name: str) -> dict:
    return {
        "id": repo_id,
        "name": name,
        "owner": {"login": "someone"},
        "html_url": f"https://github.com/someone/{name}",
        "default_branch": "main",
        "private": False,
        "description": None,
        "language": "Python",
    }


class GitHubAuthTests(unittest.TestCase):
    def test_get_tree_walks_subtrees_when_recursive_tree_is_truncated(self):
        with patch.object(
            github_auth,
            "_gh_get",
            side_effect=[
                {"truncated": True, "tree": []},
                {
                    "tree": [
                        {"path": "src", "type": "tree", "sha": "src-tree"},
                        {"path": "README.md", "type": "blob", "sha": "readme", "size": 3},
                    ]
                },
                {
                    "tree": [
                        {"path": "main.py", "type": "blob", "sha": "main", "size": 7}
                    ]
                },
            ],
        ) as request:
            tree = github_auth.get_tree("owner", "repo", "commit-sha")

        self.assertEqual(
            tree,
            [
                {"path": "README.md", "size": 3, "sha": "readme"},
                {"path": "src/main.py", "size": 7, "sha": "main"},
            ],
        )
        self.assertEqual(request.call_count, 3)

    def test_file_content_uses_blob_sha_and_accepts_empty_text(self):
        with patch.object(
            github_auth,
            "_gh_get",
            return_value={"encoding": "base64", "content": ""},
        ) as request:
            content = github_auth.get_file_content(
                "owner", "repo", "empty.py", "commit-sha", blob_sha="blob-sha"
            )

        self.assertEqual(content, "")
        request.assert_called_once_with(
            "/repos/owner/repo/git/blobs/blob-sha", token=None
        )

    def test_file_content_falls_back_to_contents_api_when_blob_is_unavailable(self):
        with patch.object(
            github_auth,
            "_gh_get",
            side_effect=[
                None,
                {"type": "file", "encoding": "base64", "content": "cHJpbnQoMSk="},
            ],
        ) as request:
            content = github_auth.get_file_content(
                "owner", "repo", "folder/a #1.py", "commit-sha", blob_sha="blob-sha"
            )

        self.assertEqual(content, "print(1)")
        self.assertEqual(request.call_args_list[1].args[0], "/repos/owner/repo/contents/folder/a%20%231.py")

    def test_list_user_repositories_paginates_with_the_users_own_token(self):
        first_page = [_repo(i, f"repo-{i}") for i in range(100)]
        second_page = [_repo(999, "mine")]

        with patch.object(
            github_auth, "_gh_get", side_effect=[first_page, second_page]
        ) as request:
            repos = github_auth.list_user_repositories("user-token")

        self.assertEqual(len(repos), 101)
        self.assertEqual(repos[-1]["name"], "mine")
        self.assertEqual(repos[-1]["github_repo_id"], 999)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args.args[0], "/user/repos")
        self.assertEqual(request.call_args.args[1]["page"], 2)
        # Only repositories the user owns, not repos they merely collaborate on.
        self.assertEqual(request.call_args.args[1]["affiliation"], "owner")
        self.assertEqual(request.call_args.kwargs["token"], "user-token")

    def test_repository_reads_are_get_only_and_send_the_user_token(self):
        calls: list[dict] = []

        def fake_get(url, headers=None, params=None, timeout=None):
            calls.append({"url": url, "authorization": headers["Authorization"]})
            if url.endswith("/branches/main"):
                return _FakeResponse({"commit": {"sha": "head"}})
            if "/git/trees/" in url:
                return _FakeResponse(
                    {
                        "truncated": False,
                        "tree": [
                            {
                                "path": "README.md",
                                "type": "blob",
                                "sha": "blob-sha",
                                "size": 3,
                            }
                        ],
                    }
                )
            if "/git/blobs/" in url:
                return _FakeResponse({"encoding": "base64", "content": "aGk="})
            if "/branches" in url:
                return _FakeResponse([{"name": "main", "commit": {"sha": "head"}}])
            if "/commits" in url:
                return _FakeResponse(
                    [
                        {
                            "sha": "head",
                            "commit": {
                                "message": "init",
                                "author": {"name": "someone", "date": "2024-01-01"},
                            },
                        }
                    ]
                )
            return _FakeResponse(
                {"type": "file", "encoding": "base64", "content": "aGk="}
            )

        def forbidden(*args, **kwargs):
            raise AssertionError("indexing must never write to the repository")

        with (
            patch.object(github_auth.requests, "get", side_effect=fake_get),
            patch.object(github_auth.requests, "post", side_effect=forbidden),
            patch.object(github_auth.requests, "put", side_effect=forbidden),
            patch.object(github_auth.requests, "patch", side_effect=forbidden),
            patch.object(github_auth.requests, "delete", side_effect=forbidden),
        ):
            head = github_auth.get_head_sha("o", "r", "main", token="user-token")
            tree = github_auth.get_tree("o", "r", "head", token="user-token")
            content = github_auth.get_file_content(
                "o", "r", "README.md", "head", blob_sha="blob-sha", token="user-token"
            )
            branches = github_auth.list_branches("o", "r", token="user-token")
            commits = github_auth.list_commits("o", "r", "head", token="user-token")

        self.assertEqual(head, "head")
        self.assertEqual(len(tree), 1)
        self.assertEqual(content, "hi")
        self.assertEqual(branches, [{"name": "main", "sha": "head"}])
        self.assertEqual(len(commits), 1)
        self.assertTrue(calls)
        self.assertTrue(
            all(call["authorization"] == "Bearer user-token" for call in calls)
        )

    def test_reads_fall_back_to_the_app_installation_without_a_user_token(self):
        with (
            patch.object(github_auth, "get_installation_token", return_value="app-token"),
            patch.object(
                github_auth.requests,
                "get",
                return_value=_FakeResponse({"commit": {"sha": "head"}}),
            ) as get,
        ):
            github_auth.get_head_sha("o", "r", "main")

        self.assertEqual(
            get.call_args.kwargs["headers"]["Authorization"], "Bearer app-token"
        )


if __name__ == "__main__":
    unittest.main()
