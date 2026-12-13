"""Update the checked-out QuPath catalog from a published GitHub release."""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRINGS = ROOT / "src/main/resources/qupath/ext/tiatoolbox/ui/strings.properties"
CATALOG = Path("catalog/catalog.json")


def update_catalog(catalog, release, *, repo, tag, jar):
    homepage = f"https://github.com/{repo}"
    url = f"{homepage}/releases/download/{tag}/{jar}"
    if release["tag_name"] != tag or release["draft"] or release["prerelease"]:
        raise ValueError(f"Expected a published, stable release for {tag}")
    if not any(
        asset["name"] == jar
        and asset["state"] == "uploaded"
        and asset["size"] > 0
        and asset["browser_download_url"] == url
        for asset in release["assets"]
    ):
        raise ValueError(f"Missing or incomplete release asset at {url}")

    # Read the extension's own compatibility declaration at the tagged commit.
    properties = {}
    for line in STRINGS.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        properties[key.strip()] = value.strip()
    minimum = properties["extension.qupath.version"]
    if not re.fullmatch(r"v\d+\.\d+\.\d+", minimum):
        raise ValueError(f"Invalid minimum QuPath version: {minimum}")

    matches = [e for e in catalog["extensions"] if e["homepage"].rstrip("/") == homepage]
    if len(matches) != 1:
        raise ValueError(f"Expected one catalog entry for {homepage}")
    extension = matches[0]
    entry = {"name": tag, "main_url": url, "version_range": {"min": minimum}}
    existing = [r for r in extension["releases"] if r["name"] == tag]
    if existing:
        if existing != [entry]:
            raise ValueError(f"Conflicting catalog entry for {tag}")
        return False

    extension["description"] = properties["extension.description"]
    extension["releases"].insert(0, entry)
    return True


if __name__ == "__main__":
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    if update_catalog(
        data, json.load(sys.stdin),
        repo=os.environ["GITHUB_REPOSITORY"], tag=os.environ["TAG"], jar=os.environ["JAR"],
    ):
        CATALOG.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
