"""The stages a page is made in: keys derived from what a result is made of, and settings read only as declared
(``core/stages.py``)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest

from tessellatum.core import pipeline
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.stages import Result, Stage, UndeclaredRead, guarded_copy


@dataclass(frozen=True)
class Knobs:
    size: int = 3
    color: str = "red"
    unused: float = 1.0

    @property
    def doubled(self) -> int:
        return self.size * 2


class Cache:
    """A stage cache that counts, as the pipeline's does (see ``pipeline._StageCache``)."""

    def __init__(self):
        self.entries, self.hits, self.misses = {}, 0, 0

    def get_or_compute(self, image, key, compute):
        if (id(image), key) in self.entries:
            self.hits += 1
            return self.entries[(id(image), key)]
        self.misses += 1
        value = self.entries[(id(image), key)] = compute()
        return value


IMAGE = np.zeros((2, 2), dtype=np.uint8)


def _sized(knobs, scale):
    return knobs.size * scale


SIZED = Stage("sized", _sized, frozenset({"knobs.size"}))
PLUS = Stage("plus", lambda sized, extra: sized + extra)


def test_a_result_is_kept_under_what_it_was_made_of():
    cache = Cache()
    first = SIZED.run(cache, IMAGE, settings={"knobs": Knobs()}, scale=2)
    again = SIZED.run(cache, IMAGE, settings={"knobs": Knobs()}, scale=2)
    assert first.value == again.value == 6 and first.key == again.key
    assert (cache.hits, cache.misses) == (1, 1)


def test_a_field_the_stage_does_not_read_changes_nothing_and_one_it_reads_makes_it_again():
    cache = Cache()
    SIZED.run(cache, IMAGE, settings={"knobs": Knobs()}, scale=2)
    SIZED.run(cache, IMAGE, settings={"knobs": Knobs(color="blue", unused=9.0)}, scale=2)
    assert (cache.hits, cache.misses) == (1, 1)
    moved = SIZED.run(cache, IMAGE, settings={"knobs": Knobs(size=4)}, scale=2)
    assert moved.value == 8 and cache.misses == 2
    SIZED.run(cache, IMAGE, settings={"knobs": Knobs()}, scale=3)
    assert cache.misses == 3


def test_a_result_made_of_another_holds_its_key_so_it_is_made_again_when_that_is():
    cache = Cache()
    small = SIZED.run(cache, IMAGE, settings={"knobs": Knobs()}, scale=2)
    big = SIZED.run(cache, IMAGE, settings={"knobs": Knobs(size=10)}, scale=2)
    on_small = PLUS.run(cache, IMAGE, small, extra=1)
    on_big = PLUS.run(cache, IMAGE, big, extra=1)
    assert (on_small.value, on_big.value) == (7, 21)
    assert on_small.key != on_big.key and small.key in on_small.key[1]


def test_a_result_not_made_is_given_as_none_and_keyed_as_none():
    seen = []
    stage = Stage("maybe", lambda result: seen.append(result) or "made", cached=False)
    made = stage.run(Cache(), IMAGE, None)
    assert seen == [None] and made.key == ("maybe", (None,), (), ())


def test_an_uncached_stage_is_made_every_time_but_keyed_the_same():
    calls = []
    stage = Stage("cheap", lambda n: calls.append(n) or n, cached=False)
    cache = Cache()
    first, second = stage.run(cache, IMAGE, n=1), stage.run(cache, IMAGE, n=1)
    assert calls == [1, 1] and first.key == second.key and (cache.hits, cache.misses) == (0, 0)


def test_a_stage_is_given_only_stage_results():
    with pytest.raises(TypeError, match="not a stage's result"):
        PLUS.run(Cache(), IMAGE, 5, extra=1)


def test_reads_name_fields_of_settings_the_stage_is_given():
    with pytest.raises(ValueError, match="'owner.field'"):
        Stage("bad", _sized, frozenset({"size"}))
    with pytest.raises(ValueError, match="isn't given"):
        SIZED.run(Cache(), IMAGE, scale=2)
    with pytest.raises(ValueError, match="isn't a field"):
        Stage("prop", _sized, frozenset({"knobs.doubled"})).run(Cache(), IMAGE, settings={"knobs": Knobs()}, scale=1)


def test_a_stage_reading_a_field_it_does_not_declare_fails():
    sneaky = Stage("sneaky", lambda knobs: (knobs.size, knobs.color), frozenset({"knobs.size"}))
    with pytest.raises(UndeclaredRead, match="stage 'sneaky' reads Knobs.color"):
        sneaky.run(Cache(), IMAGE, settings={"knobs": Knobs()})


def test_a_guarded_copy_is_its_type_and_its_properties_work_through_the_fields_declared():
    knobs = guarded_copy(Knobs(size=5), frozenset({"size"}), "s")
    assert isinstance(knobs, Knobs) and knobs.size == 5 and knobs.doubled == 10
    with pytest.raises(UndeclaredRead):
        _ = guarded_copy(Knobs(), frozenset({"color"}), "s").doubled
    assert Knobs(size=5).color == "red"  # the original is untouched


def test_the_pipeline_s_settings_can_be_guarded():
    medium = params_for_preset("Medium")
    params = guarded_copy(medium, frozenset({"num_colors"}), "s")
    handling = guarded_copy(replace(pipeline.Handling(), look="Grays"), frozenset({"look"}), "s")
    assert params.num_colors == medium.num_colors and handling.look == "Grays"
    with pytest.raises(UndeclaredRead):
        _ = params.blur_sigma
    with pytest.raises(UndeclaredRead):
        _ = handling.paints


def test_a_result_is_a_value_and_its_key():
    assert Result(3, ("k",)).value == 3


def test_a_cancellable_step_is_given_the_check_and_its_key_leaves_it_out():
    calls = []

    def step(nothing, *, value, check_cancelled):
        check_cancelled()
        return value * 2

    stage = Stage("doubled", step, cancellable=True)
    cache = Cache()
    first = stage.run(cache, IMAGE, None, check_cancelled=lambda: calls.append(1), value=2)
    second = stage.run(cache, IMAGE, None, value=2)  # the same key, without a check: kept
    assert first.value == second.value == 4 and first.key == second.key and calls == [1]
    with pytest.raises(TypeError, match="isn't cancellable"):
        Stage("plain", lambda *, value: value).run(cache, IMAGE, check_cancelled=lambda: None, value=1)


def test_every_stage_cache_key_is_derived_none_written_by_hand():
    # The stage cache is filled through stages only (``Stage.run``, ``Stage.lazy``): a key written by hand can leave out
    # what its result depends on, as two did (the look's blend kept without the eraser, the palette without the detail
    # weight). The cache's own method is the one ``get_or_compute`` in the pipeline.
    from pathlib import Path

    import tessellatum.core.pipeline as pipeline

    source = Path(pipeline.__file__).read_text(encoding="utf-8")
    assert source.count("get_or_compute(") == 1 and "def get_or_compute(" in source
