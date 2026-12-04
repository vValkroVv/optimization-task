"""Schema serialization exposes no removed correction controls."""

from dataclasses import fields

from tests.unit_tests.test_deferred_bug_fix_controls import REMOVED_FIELDS


def test_removed_controls_are_absent_from_owner_fields():
    for owner, name in REMOVED_FIELDS:
        assert name not in {field.name for field in fields(owner)}
