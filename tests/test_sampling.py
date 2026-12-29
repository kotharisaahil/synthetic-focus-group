import random
import statistics

from sfg.config import CategoricalDim, LognormalDim, ScaleDim, UniformDim
from sfg.sampling import assign_names, describe, draw_value, format_range, lognormal_params, quota_draws, sample_population


def test_lognormal_recovers_median_and_p90():
    dim = LognormalDim(type="lognormal", name="income", median=60000, p90=150000)
    rng = random.Random(1)
    vals = sorted(draw_value(dim, rng) for _ in range(40000))
    median = vals[len(vals) // 2]
    p90 = vals[int(len(vals) * 0.9)]
    assert abs(median - 60000) / 60000 < 0.03
    assert abs(p90 - 150000) / 150000 < 0.04


def test_lognormal_params_match_known_values():
    mu, sigma = lognormal_params(36000, 90000)
    assert round(mu, 2) == 10.49 and round(sigma, 2) == 0.71


def test_categorical_shares_follow_spec():
    dim = CategoricalDim(type="categorical", name="habit", options={"a": 20, "b": 30, "c": 50})
    rng = random.Random(2)
    draws = [draw_value(dim, rng) for _ in range(20000)]
    for label, pct in dim.options.items():
        assert abs(draws.count(label) / len(draws) - pct / 100) < 0.02


def test_scale_draws_are_whole_numbers_within_bounds():
    dim = ScaleDim(type="scale", name="x", mean=6.5, sd=2, low_label="lo", high_label="hi")
    rng = random.Random(3)
    draws = [draw_value(dim, rng) for _ in range(5000)]
    assert all(isinstance(v, int) and 1 <= v <= 7 for v in draws)
    assert statistics.mean(draws) > 5


def test_uniform_integer():
    dim = UniformDim(type="uniform", name="age", min=18, max=65)
    rng = random.Random(4)
    assert all(isinstance(draw_value(dim, rng), int) for _ in range(100))


def test_sampling_is_reproducible(study):
    a = sample_population(study, 12, random.Random(study.seed))
    b = sample_population(study, 12, random.Random(study.seed))
    assert a == b


def test_every_panel_matches_the_category_shares_in_the_study(study):
    """Regression: refusing repeated combinations over-picked rare types (55% daily drinkers became 38% of 24)."""
    cats = [d for d in study.population if d.type == "categorical"]
    for n in (6, 12, 24, 60):
        for seed in range(50):
            people = sample_population(study, n, random.Random(seed))
            for d in cats:
                for label, pct in d.options.items():
                    seats = sum(p[d.name] == label for p in people)
                    assert abs(seats - n * pct / 100) < 1 + 1e-9, (n, seed, label)


def test_quotas_are_right_on_average_even_when_shares_dont_divide_evenly():
    dim = CategoricalDim(type="categorical", name="habit", options={"a": 55, "b": 30, "c": 15})
    draws = [v for seed in range(4000) for v in quota_draws(dim, 5, random.Random(seed))]
    for label, pct in dim.options.items():
        assert abs(draws.count(label) / len(draws) - pct / 100) < 0.01


def test_quotas_do_not_tie_attributes_together(study):
    """Each attribute is shuffled on its own, so high age never goes with high income by construction."""
    people = [p for seed in range(400) for p in sample_population(study, 12, random.Random(seed))]
    older = [p["price_sensitivity"] for p in people if p["age"] > 41]
    younger = [p["price_sensitivity"] for p in people if p["age"] <= 41]
    assert abs(statistics.mean(older) - statistics.mean(younger)) < 0.15


def test_zero_share_options_are_never_drawn():
    dim = CategoricalDim(type="categorical", name="x", options={"never": 0, "a": 50, "b": 50, "also never": 0})
    assert set(quota_draws(dim, 200, random.Random(1))) == {"a", "b"}


def test_names_are_unique_for_the_whole_study():
    names = assign_names(12, 10, random.Random(5))  # 120 people, more than the name pool
    assert len(names) == 120 and len(set(names)) == 120


def test_first_names_never_repeat_within_a_group():
    names = assign_names(15, 12, random.Random(6))
    for g in range(15):
        firsts = [n.split()[0] for n in names[g * 12 : (g + 1) * 12]]
        assert len(set(firsts)) == 12


def test_small_studies_use_plain_first_names():
    assert all(" " not in n for n in assign_names(2, 6, random.Random(7)))


def test_custom_name_pool_is_used():
    pool = ["Haruto", "Yui", "Sota", "Hina", "Ren", "Aoi"]
    names = assign_names(1, 6, random.Random(8), pool)
    assert sorted(names) == sorted(pool)


def test_scale_description_explains_the_number():
    dim = ScaleDim(type="scale", name="price_sensitivity", mean=4, sd=1, low_label="ignores price", high_label="always hunts deals")
    text = describe(dim, 6)
    assert "6 on a 1 to 7 scale" in text and "always hunts deals" in text


def test_range_formatting():
    age = UniformDim(type="uniform", name="age", min=22, max=60, unit="years old")
    income = UniformDim(type="uniform", name="income", min=20000, max=90000, unit="USD")
    assert format_range(age, 22, 60) == "22 to 60 years old"
    assert format_range(income, 20000, 90000) == "$20,000 to $90,000"


def test_large_numbers_get_thousands_separators_in_any_currency():
    from sfg.config import LognormalDim
    from sfg.sampling import format_value

    mxn = LognormalDim(type="lognormal", name="rev", median=60000, p90=250000, unit="MXN")
    usd = LognormalDim(type="lognormal", name="inc", median=60000, p90=250000, unit="USD")
    assert format_value(mxn, 54941) == "54,941 MXN"
    assert format_value(usd, 54941) == "$54,941"
    age = UniformDim(type="uniform", name="age", min=18, max=65, unit="years old")
    assert format_value(age, 34) == "34 years old"
