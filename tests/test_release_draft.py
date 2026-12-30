from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import Mock, call


prepare = run_path(str(Path(__file__).resolve().parents[1] / ".github/release/prepare.py"))["prepare"]


class ReleaseDraftTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"release_id": 17, "candidate": "new", "previous_target": "old",
                     "version": "v1.0.0", "previous_version": "v1.0.0",
                     "expected_master": "new", "updated_at": "time"}
        self.draft = {"draft": True, "tag_name": "v1.0.0", "target_commitish": "old", "updated_at": "time"}

    def test_only_the_expected_draft_is_updated_and_remains_unpublished(self):
        payload = {"draft": True, "tag_name": "v1.0.0", "target_commitish": "new", "body": "Reviewed notes"}
        api = Mock(side_effect=[self.draft, payload])
        prepare(self.plan, "Reviewed notes", "new", api)
        self.assertEqual(api.call_args_list, [call("releases/17"), call("releases/17", payload)])

    def test_fix_a_temporary_tag_without_retargeting_the_audited_commit(self):
        plan = {**self.plan, "candidate": "old", "previous_version": "untagged-abc"}
        payload = {"draft": True, "tag_name": "v1.0.0", "target_commitish": "old", "body": "notes"}
        api = Mock(side_effect=[{**self.draft, "tag_name": "untagged-abc"}, payload])
        prepare(plan, "notes", "new", api)
        self.assertEqual(api.call_args_list, [call("releases/17"), call("releases/17", payload)])

    def test_metadata_correction_still_requires_the_reviewed_master_parent(self):
        plan = {**self.plan, "candidate": "old", "previous_version": "untagged-abc"}
        api = Mock()
        with self.assertRaisesRegex(ValueError, "Unexpected master"):
            prepare(plan, "notes", "other", api)
        api.assert_not_called()

    def test_never_retarget_to_an_unrelated_commit_or_rename_an_existing_version(self):
        for change in ({"candidate": "other"}, {"previous_version": "v0.9.0"}, {"version": ""}):
            api = Mock()
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare({**self.plan, **change}, "notes", "new", api)
            api.assert_not_called()

    def test_stale_plans_and_published_releases_never_write(self):
        for change in ({"draft": False}, {"updated_at": "later"}, {"tag_name": "v2"}, {"target_commitish": "other"}):
            api = Mock(return_value={**self.draft, **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare(self.plan, "notes", "new", api)
            api.assert_called_once_with("releases/17")
        for previous, body in [("other", "notes"), ("new", "  ")]:
            api = Mock()
            with self.assertRaises(ValueError):
                prepare(self.plan, body, previous, api)
            api.assert_not_called()

    def test_unexpected_update_response_fails_verification(self):
        valid = {"draft": True, "tag_name": "v1.0.0", "target_commitish": "new", "body": "notes"}
        for change in ({"draft": False}, {"target_commitish": "old"}, {"tag_name": "untagged-abc"}, {"body": "Different"}):
            api = Mock(side_effect=[self.draft, {**valid, **change}])
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "verify"):
                prepare(self.plan, "notes", "new", api)
            self.assertEqual(api.call_count, 2)

    def test_invalid_release_ids_never_contact_github(self):
        for release_id in (True, -1, 0, "17"):
            api = Mock()
            with self.subTest(release_id=release_id), self.assertRaises(ValueError):
                prepare({**self.plan, "release_id": release_id}, "notes", "new", api)
            api.assert_not_called()
