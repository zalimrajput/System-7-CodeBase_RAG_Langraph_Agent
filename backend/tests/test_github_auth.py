import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

import github_auth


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
        request.assert_called_once_with("/repos/owner/repo/git/blobs/blob-sha")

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


if __name__ == "__main__":
    unittest.main()
