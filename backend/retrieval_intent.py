import re
from typing import Any, Optional


def prioritize_files(
    files: list[dict[str, Any]], max_files: int
) -> list[dict[str, Any]]:
    """Trim a file list to a budget without starving part of the repository.

    Files are taken round-robin from each top-level directory, so one large
    directory cannot consume the whole indexing budget and leave the rest of
    the repository invisible to retrieval (and root files keep their own turn).
    A non-positive budget means that no file-count limit was configured.
    """
    if max_files <= 0 or len(files) <= max_files:
        return list(files)

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in files:
        normalized = item["path"].replace("\\", "/")
        top_level = normalized.split("/", 1)[0] if "/" in normalized else ""
        groups.setdefault(top_level, []).append(item)

    queues = [list(group) for group in groups.values()]
    selected: list[dict[str, Any]] = []
    while queues and len(selected) < max_files:
        remaining = []
        for queue in queues:
            if queue and len(selected) < max_files:
                selected.append(queue.pop(0))
            if queue:
                remaining.append(queue)
        queues = remaining
    return selected


def is_exhaustive_question(question: str, file_paths: Optional[list[str]] = None) -> bool:
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    asks_for_all = bool(words & {"all", "every", "each", "entire", "complete"})
    if not asks_for_all:
        return False
    asks_for_collection = bool(
        words
        & {
            "file",
            "files",
            "folder",
            "folders",
            "directory",
            "directories",
            "modules",
            "endpoints",
            "items",
        }
    )
    if asks_for_collection:
        return True
    # "show all tasks" / "list every exercise" names a collection through a
    # word this module cannot know in advance. Match it against the folders the
    # repository actually has instead of keeping a vocabulary of project nouns.
    return bool(collection_directory_paths(question, file_paths or []))


def is_folder_listing_question(question: str) -> bool:
    normalized = question.lower()
    asks_to_list = re.search(
        r"\b(list|show|display|enumerate|name|what are)\b",
        normalized,
    )
    asks_about_folders = re.search(
        r"\b(folders?|directories|directory|repo structure|repository structure)\b",
        normalized,
    )
    return bool(asks_to_list and asks_about_folders)


def is_directory_file_listing_question(question: str) -> bool:
    normalized = question.lower()
    asks_to_list = re.search(
        r"\b(list|show|display|enumerate|name|what are|what files?)\b",
        normalized,
    )
    asks_for_files = re.search(r"\bfiles?\b", normalized)
    # "folders" (plural) is how people normally ask; \bfolder\b never matches it.
    asks_about_directory = re.search(r"\b(folders?|directory|directories)\b", normalized)
    asks_for_all = re.search(r"\b(all|every|each|available)\b", normalized)
    return bool(
        asks_for_files
        and asks_about_directory
        and (asks_to_list or asks_for_all)
    )


def requested_directory_path(question: str, file_paths: list[str]) -> Optional[str]:
    directories: set[str] = set()
    for path in file_paths:
        parts = path.replace("\\", "/").split("/")
        directories.update("/".join(parts[:index]) for index in range(1, len(parts)))

    normalized_question = question.replace("\\", "/").lower()
    matches = [
        directory for directory in directories
        # A sentence-ending period follows the folder name ("... in the
        # backend.") but a dot that starts a file extension does not count.
        if re.search(
            rf"(?<![\w.-]){re.escape(directory.lower())}(?![\w-])(?!\.[a-z0-9])",
            normalized_question,
        )
    ]
    return max(matches, key=len) if matches else None


def requested_directory_paths(question: str, file_paths: list[str]) -> list[str]:
    """Every indexed directory the question names, in the order it names them.

    "show backend and frontend files and folders" names two directories; the
    old single-directory resolution kept only one and silently dropped the
    other, so the answer listed half of what was asked for.
    """
    directories: set[str] = set()
    for path in file_paths:
        parts = path.replace("\\", "/").split("/")
        directories.update("/".join(parts[:index]) for index in range(1, len(parts)))

    normalized_question = question.replace("\\", "/").lower()
    matched: list[tuple[int, str]] = []
    for directory in directories:
        match = re.search(
            rf"(?<![\w.-]){re.escape(directory.lower())}(?![\w-])(?!\.[a-z0-9])",
            normalized_question,
        )
        if match:
            matched.append((match.start(), directory))
    matched.sort(key=lambda item: (item[0], -len(item[1])))

    ordered = list(dict.fromkeys(directory for _position, directory in matched))
    # "frontend/src" is already covered by "frontend": one file list is enough.
    return [
        directory for directory in ordered
        if not any(
            other != directory and directory.startswith(other + "/")
            for other in ordered
        )
    ]


def is_file_content_request(question: str) -> bool:
    normalized = question.lower()
    asks_for_collection = (
        re.search(r"\b(all|every|each|entire)\b", normalized)
        and re.search(r"\b(files|folders|directories)\b", normalized)
    )
    if asks_for_collection:
        return False
    asks_to_show = re.search(
        r"\b(show|display|print|output|provide|give|paste)\b",
        normalized,
    )
    asks_for_source = re.search(
        r"\b(file|source|contents?|code|implementation)\b"
        r"|(?:[\w.-]+[\\/])*[\w.-]+\.[a-z0-9]{1,8}\b",
        normalized,
    )
    if asks_to_show and asks_for_source:
        return True
    # "What does backend/models.py contain?" asks for a named file's body even
    # though it uses no show/display verb.
    asks_about_file_body = re.search(
        r"\b(contain|contains|contained|contents?|inside|read|open)\b",
        normalized,
    )
    return bool(asks_about_file_body and explicit_file_reference(question))


def explicit_file_reference(question: str) -> Optional[str]:
    match = re.search(
        # A trailing sentence period is allowed; a second extension is not.
        r"(?<![\w.-])(?:[\w.-]+[\\/])*[\w.-]+\.[a-z0-9]{1,8}(?![\w-])(?!\.[a-z0-9])",
        question,
        re.IGNORECASE,
    )
    return match.group(0) if match else None


def requested_file_path(question: str, file_paths: list[str]) -> Optional[str]:
    normalized_question = question.replace("\\", "/").lower()
    normalized_paths = {path: path.replace("\\", "/").lower() for path in file_paths}
    exact_matches = [
        path for path, normalized_path in normalized_paths.items()
        if normalized_path in normalized_question
    ]
    if exact_matches:
        return max(exact_matches, key=len)

    reference = explicit_file_reference(question)
    if not reference:
        return None
    basename = reference.replace("\\", "/").rsplit("/", 1)[-1].lower()
    matches = [
        path for path, normalized_path in normalized_paths.items()
        if normalized_path.rsplit("/", 1)[-1] == basename
    ]
    return matches[0] if len(matches) == 1 else None


def folder_summary_file_paths(file_paths: list[str]) -> list[str]:
    """Choose one representative indexed file per top-level folder."""
    normalized_paths = [path.replace("\\", "/") for path in file_paths]
    root_readmes = [
        path for path in normalized_paths
        if "/" not in path and path.rsplit("/", 1)[-1].lower().startswith("readme")
    ]
    folder_files: dict[str, list[str]] = {}
    for path in normalized_paths:
        parts = path.split("/")
        if len(parts) > 1:
            folder_files.setdefault(parts[0], []).append(path)

    selected = root_readmes[:1]
    for folder, paths in sorted(folder_files.items()):
        def priority(path: str) -> tuple[int, str]:
            relative = path[len(folder) + 1 :]
            basename = relative.rsplit("/", 1)[-1].lower()
            is_direct = "/" not in relative
            is_readme = basename.startswith("readme")
            is_markdown = path.lower().endswith((".md", ".mdx", ".rst"))
            return (
                0 if is_direct and is_readme else
                1 if is_readme else
                2 if is_direct and is_markdown else
                3 if is_markdown else
                4 if is_direct else
                5,
                path.lower(),
            )

        selected.append(min(paths, key=priority))
    return selected


def is_architecture_question(question: str) -> bool:
    normalized = question.lower()
    asks_about_system = re.search(
        r"\b(project|repository|repo|codebase|system|application|app)\b",
        normalized,
    )
    asks_for_architecture = re.search(
        r"\b(architecture|structure|system design)\b",
        normalized,
    )
    return bool(asks_about_system and asks_for_architecture)


def is_overview_question(question: str) -> bool:
    normalized = question.lower()
    asks_about_repo = re.search(
        r"\b(what is|what does|about|purpose of|overview of|describe|explain|summari[sz]e)\b"
        r".*\b(repository|repo|project|codebase)\b",
        normalized,
    ) or re.search(
        r"\b(repository|repo|project|codebase)\b.*\b(about|purpose|overview|do)\b",
        normalized,
    )
    asks_for_overview = re.search(r"\boverview\b", normalized)
    asks_for_summary = re.search(r"\b(summari[sz]e|summary|describe)\b", normalized)
    asks_about_specific_symbol = re.search(
        r"\b(function|method|class|file|module|endpoint)\b",
        normalized,
    )
    return bool(
        asks_about_repo
        or asks_for_overview
        or is_architecture_question(question)
        or (asks_for_summary and not asks_about_specific_symbol)
    )


def overview_file_paths(file_paths: list[str]) -> list[str]:
    """Choose overview anchors from repository docs and discovered root files."""
    normalized = [path.replace("\\", "/") for path in file_paths]
    readmes = [path for path in normalized if path.rsplit("/", 1)[-1].lower().startswith("readme")]
    root_readmes = [path for path in readmes if "/" not in path]
    root_files = [path for path in normalized if "/" not in path]
    if readmes:
        preferred = (
            root_readmes
            + [path for path in readmes if path not in root_readmes]
            + [path for path in root_files if path not in readmes]
        )
        return list(dict.fromkeys(preferred))

    docs = [
        path for path in normalized
        if path.lower().endswith((".md", ".mdx", ".rst", ".txt", ".adoc"))
    ]
    return list(dict.fromkeys([*docs, *root_files]))


_NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_QUESTION_STOPWORDS = {
    "a", "all", "an", "and", "any", "are", "as", "at", "be", "by", "can",
    "do", "does", "each", "entire", "every", "for", "from", "give", "how",
    "i", "in", "inside", "into", "is", "it", "its", "list", "me", "of",
    "on", "or", "please", "show", "the", "their", "them", "then", "there",
    "these", "this", "those", "to", "us", "what", "which", "with", "you",
}


def _name_tokens(text: str) -> set[str]:
    """Words in a question or path segment, with number words folded to digits.

    Hyphens and underscores are treated like spaces, and common English number
    words are normalized so natural-language folder references can match paths.
    """
    words = re.findall(
        r"[a-z]+|\d+", text.lower().replace("_", " ").replace("-", " ")
    )
    return {_NUMBER_WORDS.get(word, word) for word in words}


def _directories(file_paths: list[str]) -> set[str]:
    directories: set[str] = set()
    for path in file_paths:
        parts = path.replace("\\", "/").split("/")
        directories.update("/".join(parts[:index]) for index in range(1, len(parts)))
    return directories


def collection_directory_paths(question: str, file_paths: list[str]) -> list[str]:
    """Directories the question names, using the repository's own folder names.

    Folder names are matched against the indexed path segments, so this works
    with repository-specific names rather than a fixed folder vocabulary. Only
    the most specific match survives.
    """
    question_tokens = _name_tokens(question) - _QUESTION_STOPWORDS
    if not question_tokens:
        return []

    scores: dict[str, int] = {}
    for directory in _directories(file_paths):
        score = 0
        for segment in reversed(directory.split("/")):
            segment_tokens = _name_tokens(segment) - _QUESTION_STOPWORDS
            if not segment_tokens or not segment_tokens <= question_tokens:
                break
            score += len(segment_tokens)
        if score:
            scores[directory] = score

    if not scores:
        return []
    strongest_match = max(scores.values())
    matches = [
        directory for directory, score in scores.items()
        if score == strongest_match
    ]
    return [
        directory for directory in matches
        if not any(
            other != directory and other.startswith(directory + "/")
            for other in matches
        )
    ]


def collection_file_paths(question: str, file_paths: list[str]) -> list[str]:
    """Every indexed file under the directories the question describes.

    Returns an empty list when the question names no existing folder, so the
    caller falls back to normal retrieval rather than guessing.
    """
    files: list[str] = []
    for directory in collection_directory_paths(question, file_paths):
        prefix = directory.rstrip("/").lower() + "/"
        files.extend(
            path for path in file_paths
            if path.replace("\\", "/").lower().startswith(prefix)
        )
    return list(dict.fromkeys(files))
