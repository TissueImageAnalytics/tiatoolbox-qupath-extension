"""Exercise the release workflow without publishing or accessing GitHub."""

import unittest
from unittest.mock import patch

import update_catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.previous = {"name": "v1.0.0", "version_range": {"min": "v0.6.0"}}
        self.extension = {"homepage": "https://github.com/org/repo", "releases": [self.previous]}
        self.asset = {
            "name": "extension.jar", "state": "uploaded", "size": 123,
            "browser_download_url": "https://github.com/org/repo/releases/download/v2.0.0/extension.jar",
        }
        self.release = {"tag_name": "v2.0.0", "draft": False, "prerelease": False, "assets": [self.asset]}

    def update(self):
        return update_catalog.update_catalog(
            {"extensions": [self.extension]}, self.release, repo="org/repo", tag="v2.0.0", jar="extension.jar"
        )

    @patch("update_catalog.STRINGS")
    def test_uses_tagged_metadata_and_preserves_existing_releases_on_retry(self, strings):
        strings.read_text.return_value = "extension.qupath.version = v0.8.0\nextension.description = Train models"
        self.assertTrue(self.update())
        self.assertFalse(self.update())
        current, previous = self.extension["releases"]
        self.assertEqual(previous, self.previous)
        self.assertEqual(current["version_range"], {"min": "v0.8.0"})
        self.assertEqual(current["main_url"], self.asset["browser_download_url"])
        self.assertEqual(self.extension["description"], "Train models")

    def test_rejects_incomplete_or_unexpected_assets(self):
        for change in ({"state": "new"}, {"size": 0}, {"name": "wrong.jar"}, {"browser_download_url": ""}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.release["assets"] = [self.asset | change]
                self.update()
        self.assertEqual(self.extension["releases"], [self.previous])

    def test_does_not_replace_a_conflicting_entry(self):
        self.assertTrue(self.update())
        self.extension["releases"][0]["main_url"] = "https://example.org/other.jar"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.update()
