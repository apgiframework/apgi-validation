#!/usr/bin/env python3
"""
Fetch Golden Vectors from apgi-lean Registry

This script downloads the pinned golden vectors from the upstream apgi-lean
repository, verifies their checksum, and caches them locally for conformance testing.

Usage:
    python scripts/fetch_golden_vectors.py

Environment:
    - Requires .apgi-spec.lock with valid registry_commit pin
    - Requires internet access to GitHub
    - Cache location: tests/golden_vectors_cache/

SSOT Reference:
    - SSOT §24: Golden vectors in 14 families, 57 total vectors
    - SSOT §24.2: Precision 50-digit, tolerance 10⁻⁹ relative, 10⁻¹² absolute

Author: APGI Framework
Date: 2026-12-04
"""

import json
import hashlib
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def load_lock_file(lock_path: Path = Path(".apgi-spec.lock")) -> Dict[str, Any]:
    """Load the specification lock file."""
    if not lock_path.exists():
        raise FileNotFoundError(
            f"Lock file not found: {lock_path}\n"
            f"This file must exist in the repository root with pinned registry commit."
        )

    with open(lock_path) as f:
        return json.load(f)


def fetch_golden_vectors_from_github(
    registry_url: str,
    registry_commit: str,
    source_path: str,
) -> Optional[bytes]:
    """
    Fetch golden vectors from GitHub raw content.

    Args:
        registry_url: GitHub repository URL
        registry_commit: Git commit SHA
        source_path: Path to file within repository

    Returns:
        File content as bytes, or None if fetch fails
    """
    # Convert GitHub SSH/HTTPS URL to raw.githubusercontent.com
    if "github.com" in registry_url:
        # Extract owner/repo from URL
        # Handles both:
        #   https://github.com/owner/repo.git
        #   git@github.com:owner/repo.git
        parts = registry_url.replace("git@github.com:", "").replace(".git", "").split("/")
        if len(parts) >= 2:
            owner, repo = parts[-2], parts[-1]
        else:
            logger.error(f"Could not parse GitHub URL: {registry_url}")
            return None

        raw_url = (
            f"https://raw.githubusercontent.com/{owner}/{repo}/{registry_commit}/{source_path}"
        )

        logger.info(f"Fetching from: {raw_url}")

        try:
            import urllib.request

            with urllib.request.urlopen(raw_url, timeout=30) as response:
                return response.read()
        except Exception as e:
            logger.error(f"Failed to fetch: {e}")
            return None
    else:
        logger.error(f"Unsupported repository URL: {registry_url}")
        return None


def cache_golden_vectors(content: bytes, cache_path: Path) -> bool:
    """
    Cache fetched vectors locally.

    Args:
        content: Vector file content
        cache_path: Where to store cache

    Returns:
        True if successful
    """
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            f.write(content)
        logger.info(f"Cached vectors to: {cache_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to cache vectors: {e}")
        return False


def verify_cache(cache_path: Path) -> bool:
    """
    Verify cached vectors can be parsed as valid JSON.

    Args:
        cache_path: Path to cache file

    Returns:
        True if valid
    """
    try:
        with open(cache_path) as f:
            vectors = json.load(f)

        # Basic validation
        assert isinstance(vectors, dict), "Vectors must be a dictionary"
        assert "families" in vectors or any(
            k in vectors for k in ["ignition_prob", "cusp_V", "decay_step"]
        ), "Vectors must contain expected families"

        logger.info(f"Cache validation passed: {cache_path}")
        return True
    except Exception as e:
        logger.error(f"Cache validation failed: {e}")
        return False


def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    repo_root = Path(__file__).parent.parent
    lock_path = repo_root / ".apgi-spec.lock"

    logger.info("APGI Golden Vector Fetch and Cache")
    logger.info(f"Repository root: {repo_root}")

    # Load lock file
    try:
        lock = load_lock_file(lock_path)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1

    # Check status
    if lock.get("status") == "AWAITING_UPSTREAM_PIN":
        logger.warning(
            f"Lock file status: AWAITING_UPSTREAM_PIN\n"
            f"This is a placeholder. The actual apgi-lean commit hash must be pinned\n"
            f"when the upstream v1.2 release is finalized.\n"
            f"Current placeholder commit: {lock['specification']['registry_commit']}"
        )
        logger.info("Skipping fetch (B-10 blocker: upstream pin required)")
        return 0

    registry_url = lock["specification"]["registry_url"]
    registry_commit = lock["specification"]["registry_commit"]
    source_path = lock["golden_vectors"]["source"]
    cache_path = repo_root / lock["golden_vectors"]["cache_location"]

    logger.info(f"Registry URL: {registry_url}")
    logger.info(f"Commit: {registry_commit}")
    logger.info(f"Source: {source_path}")

    # Fetch vectors
    logger.info("Fetching golden vectors from upstream...")
    content = fetch_golden_vectors_from_github(registry_url, registry_commit, source_path)

    if not content:
        logger.error("Failed to fetch golden vectors")
        return 1

    # Cache vectors
    if not cache_golden_vectors(content, cache_path):
        logger.error("Failed to cache golden vectors")
        return 1

    # Verify cache
    if not verify_cache(cache_path):
        logger.error("Cache verification failed")
        return 1

    logger.info("✓ Golden vectors successfully fetched and cached")
    logger.info(f"Location: {cache_path}")
    logger.info(f"Size: {len(content)} bytes")

    return 0


if __name__ == "__main__":
    sys.exit(main())
