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

import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)
PINNED_REGISTRY_COMMIT = "dd662cc5d7cbdb91909a54c8346617c157b3a978"
PINNED_SOURCE_PATH = "verification/python/golden_vectors.json"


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
    # Only permit the canonical upstream host and immutable full commit pins.
    # The registry URL is part of a checked-in lock file, but still validate it
    # before using urllib. Keep these values synchronized with .apgi-spec.lock.
    if registry_url.rstrip("/").removesuffix(".git") != "https://github.com/apgiframework/apgi-lean":
        logger.error("Unsupported registry URL")
        return None
    if registry_commit != PINNED_REGISTRY_COMMIT or not re.fullmatch(r"[0-9a-f]{40}", registry_commit):
        logger.error("Registry commit does not match the immutable v1.2 pin")
        return None
    if source_path != PINNED_SOURCE_PATH:
        logger.error("Unsupported golden-vector source path")
        return None

    logger.info("Fetching pinned upstream golden vectors")
    try:
        import urllib.request

        # Only static URL reaches urllib; dynamic registry values are rejected above.
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        with urllib.request.urlopen(
            "https://raw.githubusercontent.com/apgiframework/apgi-lean/dd662cc5d7cbdb91909a54c8346617c157b3a978/verification/python/golden_vectors.json",
            timeout=30,
        ) as response:  # nosec B310: immutable literal URL points to the reviewed upstream pin
            return response.read()
    except Exception as e:
        logger.error("Failed to fetch pinned golden vectors: %s", e)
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

        # Verify all pinned families and vector count are present.
        assert isinstance(vectors, dict), "Vectors must be a dictionary"
        family_names = {
            "ignition_prob",
            "cusp_V",
            "cusp_equilibria",
            "landauer",
            "euler_step",
            "decay_step",
            "hazard_prob",
            "leak_step",
            "ne_clamp",
            "threshold_step",
            "psi",
            "prec_eff",
            "ema_update",
            "trajectory",
        }
        assert family_names <= vectors.keys(), "Vectors are missing required families"
        assert sum(len(vectors[name]) for name in family_names) == 57, "Expected 57 vectors"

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

    if lock.get("status") != "PINNED":
        logger.error("Golden-vector registry lock is not pinned; refusing to report success")
        return 1

    registry_url = lock["specification"]["registry_url"]
    registry_commit = lock["specification"]["registry_commit"]
    source_path = lock["golden_vectors"]["source"]
    cache_path = repo_root / lock["golden_vectors"]["cache_location"]
    expected_sha256 = lock["golden_vectors"]["sha256"]

    logger.info(f"Registry URL: {registry_url}")
    logger.info(f"Commit: {registry_commit}")
    logger.info(f"Source: {source_path}")

    # Fetch vectors
    logger.info("Fetching golden vectors from upstream...")
    content = fetch_golden_vectors_from_github(registry_url, registry_commit, source_path)

    if not content:
        logger.error("Failed to fetch golden vectors")
        return 1

    actual_sha256 = hashlib.sha256(content).hexdigest()
    if actual_sha256 != expected_sha256:
        logger.error("Golden-vector SHA-256 mismatch: expected %s, received %s", expected_sha256, actual_sha256)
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
