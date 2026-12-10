from concurrent.futures import ThreadPoolExecutor

import pytest

from run_store import RunStore


def test_expired_entries_are_not_returned():
    now = [0.0]
    store = RunStore(ttl_seconds=10, clock=lambda: now[0])
    store.put("run", {"ok": True})

    now[0] = 10.0
    assert store.pop("run") is None


def test_store_is_bounded_and_evicts_oldest_entry():
    store = RunStore(max_entries=2)
    store.put("one", {"value": 1})
    store.put("two", {"value": 2})
    store.put("three", {"value": 3})

    assert store.pop("one") is None
    assert store.pop("two") == {"value": 2}
    assert store.pop("three") == {"value": 3}


def test_store_supports_concurrent_independent_runs():
    store = RunStore(max_entries=200)

    def save_result(index):
        run_id = f"run-{index}"
        store.put(run_id, {"index": index})

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(save_result, range(100)))

    assert [store.pop(f"run-{index}") for index in range(100)] == [
        {"index": index} for index in range(100)
    ]


@pytest.mark.parametrize(
    "kwargs",
    [{"max_entries": 0}, {"ttl_seconds": 0}],
)
def test_store_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        RunStore(**kwargs)
