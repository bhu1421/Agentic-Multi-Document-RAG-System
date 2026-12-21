"""
Document, web URL, and GitHub repository loaders.
"""

import ipaddress
import os
import re
import shutil
import socket
from pathlib import Path
from urllib.parse import urlparse

from langchain_community.document_loaders import (
    CSVLoader,
    GitLoader,
    PyMuPDFLoader,
    TextLoader,
    WebBaseLoader,
)

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
DATA_DIR.mkdir(exist_ok=True)

CLONED_REPOS_DIR = Path(config.CLONED_REPOS_DIR)
CLONED_REPOS_DIR.mkdir(exist_ok=True)


def is_safe_public_url(url: str) -> bool:
    """Validate that *url* uses http(s) and does not point to a private/local IP."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False

    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False

    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        return False

    try:
        addr_info = socket.getaddrinfo(host, None)
    except OSError:
        return False

    for _, _, _, _, sockaddr in addr_info:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False

    return True


def _attach_metadata(docs, user_id: str | None = None, origin: str = "local"):
    """Normalise source label and attach user_id + origin metadata."""
    uid = user_id or "public"
    for doc in docs:
        source = doc.metadata.get("source")
        if source and not str(source).startswith("http"):
            doc.metadata["source"] = os.path.basename(str(source))
        doc.metadata["user_id"] = uid
        doc.metadata.setdefault("origin", origin)
    return docs


def load_documents(file_path: str, user_id: str | None = None):
    """Load a local document supported by the UI/requirements (.pdf, .txt, .md, .csv)."""
    ext = os.path.splitext(file_path)[1].lower()

    try:
        if ext == ".pdf":
            loader = PyMuPDFLoader(file_path)
        elif ext in (".txt", ".md"):
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".csv":
            loader = CSVLoader(file_path)
        else:
            logger.warning("[Loader] Unsupported file extension: %s", ext)
            return []

        docs = _attach_metadata(loader.load(), user_id=user_id, origin="local")
        logger.info("[Loader] Loaded %d doc(s) from '%s'", len(docs), os.path.basename(file_path))
        return docs
    except Exception as exc:
        logger.error("[Loader] Error loading '%s': %s", file_path, exc)
        return []


def load_web_urls(urls: list[str], user_id: str | None = None):
    """Load documents from validated public HTTP(S) URLs."""
    safe_urls = []
    for url in urls:
        if is_safe_public_url(url):
            safe_urls.append(url.strip())
        else:
            logger.warning("[Loader] Blocked unsafe or unreachable URL: %s", url)

    if not safe_urls:
        return []

    try:
        docs = WebBaseLoader(safe_urls).load()
        docs = _attach_metadata(docs, user_id=user_id, origin="web")
        logger.info("[Loader] Loaded %d page(s) from %d URL(s)", len(docs), len(safe_urls))
        return docs
    except Exception as exc:
        logger.error("[Loader] Error loading web URLs: %s", exc)
        return []


def load_github_repo(repo_url: str, user_id: str | None = None):
    """Clone a public GitHub repository and load source/markdown files."""
    if not repo_url:
        return []

    parsed = urlparse(repo_url.strip())
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in {"github.com", "www.github.com"}:
        logger.warning("[Loader] Only https://github.com repositories are allowed: %s", repo_url)
        return []

    try:
        repo_name = parsed.path.rstrip("/").split("/")[-1]
        if repo_name.endswith(".git"):
            repo_name = repo_name[:-4]
        if not repo_name:
            return []

        safe_user = re.sub(r"[^\w-]", "_", user_id or "public") or "public"
        safe_repo = re.sub(r"[^\w.-]", "_", repo_name).strip(".") or "repo"
        repo_root = CLONED_REPOS_DIR / safe_user
        repo_root.mkdir(parents=True, exist_ok=True)
        repo_path = str(repo_root / safe_repo)

        for branch in ("main", "master", "develop"):
            if os.path.exists(repo_path):
                shutil.rmtree(repo_path, ignore_errors=True)
            try:
                loader = GitLoader(
                    clone_url=repo_url.strip(),
                    repo_path=repo_path,
                    branch=branch,
                    file_filter=lambda fp: fp.endswith((".py", ".md", ".txt", ".js", ".ts")),
                )
                docs = _attach_metadata(loader.load(), user_id=user_id, origin="github")
                logger.info(
                    "[Loader] Cloned '%s' (branch: %s) — %d file(s) loaded.",
                    safe_repo, branch, len(docs),
                )
                return docs
            except Exception:
                logger.debug("[Loader] Branch '%s' unavailable for '%s', trying next.", branch, safe_repo)

        if os.path.exists(repo_path):
            shutil.rmtree(repo_path, ignore_errors=True)
        logger.warning("[Loader] Could not load repo '%s' on any default branch.", repo_url)
        return []
    except Exception as exc:
        logger.error("[Loader] Error loading GitHub repo '%s': %s", repo_url, exc)
        return []
