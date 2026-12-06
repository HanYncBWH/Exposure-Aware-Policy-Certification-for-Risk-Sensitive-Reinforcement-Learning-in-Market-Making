from __future__ import annotations

from abides_fkmm.persistent_transition_cache import PersistentTransitionCache


def test_batched_sqlite_put_is_identical_to_individual_put(tmp_path):
    entries = [
        (("state", index), {"target": index / 7.0, "actions": [0, index % 9]})
        for index in range(32)
    ]
    individual = PersistentTransitionCache(
        tmp_path / "individual.sqlite", "test"
    )
    batched = PersistentTransitionCache(tmp_path / "batched.sqlite", "test")
    try:
        for key, value in entries:
            individual.put(key, value)
        batched.put_many(entries)
        assert [individual.get(key) for key, _value in entries] == [
            batched.get(key) for key, _value in entries
        ]
        assert individual.stats()["persistent_transition_cache_entries"] == 32
        assert batched.stats()["persistent_transition_cache_entries"] == 32
        assert batched.stats()["persistent_transition_cache_stores"] == 32
    finally:
        individual.close()
        batched.close()
