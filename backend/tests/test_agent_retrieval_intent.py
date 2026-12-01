import unittest

from retrieval_intent import (
    collection_directory_paths,
    collection_file_paths,
    is_directory_file_listing_question,
    is_architecture_question,
    is_exhaustive_question,
    is_file_content_request,
    is_folder_listing_question,
    is_overview_question,
    folder_summary_file_paths,
    requested_file_path,
    requested_directory_path,
    overview_file_paths,
    prioritize_files,
)


class RetrievalIntentTests(unittest.TestCase):
    def test_detects_collection_using_the_indexed_repository_paths(self):
        paths = ["labs/phase-3/exercises/solve.py"]
        question = "show all exercises in phase three"
        self.assertTrue(is_exhaustive_question(question, paths))
        self.assertEqual(
            collection_file_paths(question, paths),
            ["labs/phase-3/exercises/solve.py"],
        )

    def test_keeps_specific_function_questions_focused(self):
        self.assertFalse(is_exhaustive_question("explain the forward function"))

    def test_detects_repository_overview_question(self):
        self.assertTrue(is_overview_question("What is this repository about?"))
        self.assertFalse(is_overview_question("Explain the forward function"))
        self.assertFalse(is_overview_question("Summarize the forward function"))

    def test_detects_architecture_requests_as_repository_overviews(self):
        question = "show the full architecture of project"
        self.assertTrue(is_architecture_question(question))
        self.assertTrue(is_overview_question(question))
        self.assertFalse(is_architecture_question("explain the architecture class"))

    def test_detects_complete_folder_listing_request(self):
        question = "List all the main folders and their purposes"
        self.assertTrue(is_exhaustive_question(question))
        self.assertTrue(is_folder_listing_question(question))
        self.assertFalse(is_folder_listing_question("Explain the folder layout in config.py"))

    def test_detects_file_listing_inside_a_folder(self):
        question = "show all files available in frontend folder"

        self.assertTrue(is_directory_file_listing_question(question))
        self.assertTrue(is_directory_file_listing_question("list files in frontend folder"))
        self.assertTrue(is_directory_file_listing_question("what files are in frontend folder"))
        self.assertFalse(is_directory_file_listing_question("List all main folders"))

    def test_resolves_requested_directory_from_indexed_paths(self):
        paths = [
            "README.md",
            "frontend/app/page.tsx",
            "frontend/lib/api.ts",
            "backend/auth.py",
        ]

        self.assertEqual(
            requested_directory_path(
                "show all files available in frontend folder",
                paths,
            ),
            "frontend",
        )

    def test_detects_requests_to_show_source_code(self):
        self.assertTrue(is_file_content_request("show authentication code file"))
        self.assertTrue(is_file_content_request("display the contents of auth.py"))
        self.assertTrue(is_file_content_request("show auth.py"))
        self.assertFalse(is_file_content_request("how does authentication work?"))
        self.assertFalse(is_file_content_request("show all code files"))

    def test_resolves_explicit_file_name_to_repository_path(self):
        paths = ["README.md", "backend/auth.py", "src/auth_helpers.py"]

        self.assertEqual(
            requested_file_path("show auth.py file", paths),
            "backend/auth.py",
        )
        self.assertEqual(
            requested_file_path("show backend/auth.py", paths),
            "backend/auth.py",
        )
        self.assertIsNone(requested_file_path("show missing.py", paths))

    def test_selects_a_representative_file_for_every_top_level_folder(self):
        paths = [
            "README.md",
            "day-17-svm-clustering/SVM Clustering.md",
            "day-17-svm-clustering/Tasks/task.py",
            "day-18-pca-pipelines/PCA.md",
            "day-19-neural-networks/Neural Networks.md",
        ]

        self.assertEqual(
            folder_summary_file_paths(paths),
            [
                "README.md",
                "day-17-svm-clustering/SVM Clustering.md",
                "day-18-pca-pipelines/PCA.md",
                "day-19-neural-networks/Neural Networks.md",
            ],
        )

    def test_prefers_readmes_and_project_metadata_for_overview(self):
        paths = [
            "README.md",
            "package.json",
            "day-19-neural-networks/Neural Networks.md",
            "src/model.py",
        ]

        self.assertEqual(
            overview_file_paths(paths),
            ["README.md", "package.json"],
        )

    def test_uses_markdown_docs_when_repository_has_no_readme(self):
        paths = [
            "day-19-neural-networks/Neural Networks.md",
            "day-18-pca/PCA.md",
            "src/model.py",
        ]

        self.assertEqual(
            overview_file_paths(paths),
            ["day-19-neural-networks/Neural Networks.md", "day-18-pca/PCA.md"],
        )

    def test_overview_uses_unfamiliar_root_files_without_manifest_names(self):
        paths = ["service.customcfg", "docs/guide.adoc", "modules/entry.customlang"]

        self.assertEqual(
            overview_file_paths(paths),
            ["docs/guide.adoc", "service.customcfg"],
        )

    def test_overview_anchors_follow_the_repository_not_one_stack(self):
        self.assertEqual(
            overview_file_paths(["README.md", "go.mod", "cmd/api/main.go"]),
            ["README.md", "go.mod"],
        )
        self.assertEqual(
            overview_file_paths(["README.md", "DESCRIPTION", "R/model.R"]),
            ["README.md", "DESCRIPTION"],
        )
        self.assertEqual(
            overview_file_paths(["README.md", "App.csproj", "Program.cs"]),
            ["README.md", "App.csproj", "Program.cs"],
        )

    def test_selects_files_from_the_most_specific_matching_repository_folder(self):
        paths = [
            "labs/phase-2/exercises/solve.py",
            "labs/phase-2/notes.md",
            "labs/phase-3/exercises/other.py",
            "archive/phase-2/notes.md",
        ]

        self.assertEqual(
            collection_directory_paths("show all exercises in phase two", paths),
            ["labs/phase-2/exercises"],
        )
        self.assertEqual(
            collection_file_paths("show all exercises in phase two", paths),
            ["labs/phase-2/exercises/solve.py"],
        )

    def test_file_budget_balances_across_repository_directories(self):
        files = [
            {"path": "modules/a.py"},
            {"path": "modules/b.py"},
            {"path": "examples/demo.py"},
            {"path": "README.md"},
        ]

        self.assertEqual(
            prioritize_files(files, max_files=3),
            [files[0], files[2], files[3]],
        )

    def test_zero_file_budget_means_no_file_count_limit(self):
        files = [{"path": "one/file.py"}, {"path": "two/file.go"}]
        self.assertEqual(prioritize_files(files, max_files=0), files)


if __name__ == "__main__":
    unittest.main()
