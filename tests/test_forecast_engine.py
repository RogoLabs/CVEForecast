"""
Tests for the v0.12 forecasting core: covariates, transforms, backtest, intervals.

These pin the properties the pipeline depends on rather than specific accuracy
numbers, which move as data arrives.
"""

import numpy as np
import pandas as pd
import pytest
from core.covariates import (
    build_future_covariates,
    business_days_for_index,
    business_days_in_month,
    denormalise_by_business_days,
    normalise_by_business_days,
)
from core.intervals import apply_intervals, build_intervals, pooled_residuals, validate_coverage
from core.transforms import damp_forecast_path, from_log_space, to_log_space, trim_to_window
from darts import TimeSeries
from validation.rolling_origin import (
    BacktestResult,
    RollingOriginBacktest,
    mark_naive_baselines,
    rank_models,
    seasonal_naive_mae,
)


def make_series(n=60, start=1000.0, growth=1.02):
    values = [start * growth**i for i in range(n)]
    index = pd.date_range('2019-01-31', periods=n, freq='ME')
    return TimeSeries.from_series(pd.Series(values, index=index))


class TestCovariates:
    def test_business_days_in_expected_range(self):
        index = pd.date_range('2020-01-31', periods=48, freq='ME')
        bdays = business_days_for_index(index)
        assert bdays.min() >= 19
        assert bdays.max() <= 23

    def test_known_month(self):
        # February 2026: 1st is a Sunday, 28 days -> 20 business days
        assert business_days_in_month(pd.Timestamp('2026-02-28')) == 20

    def test_normalise_roundtrip(self):
        series = make_series(24)
        restored = denormalise_by_business_days(normalise_by_business_days(series))
        np.testing.assert_allclose(restored.values().flatten(), series.values().flatten(), rtol=1e-9)

    def test_future_covariates_shape(self):
        cov = build_future_covariates(pd.Timestamp('2024-01-31'), pd.Timestamp('2025-12-31'))
        assert len(cov) == 24
        assert cov.width == 13  # 12 month dummies + business days

    def test_future_covariates_without_business_days(self):
        cov = build_future_covariates(
            pd.Timestamp('2024-01-31'), pd.Timestamp('2024-12-31'), include_business_days=False
        )
        assert cov.width == 12

    def test_empty_range_rejected(self):
        with pytest.raises(ValueError):
            build_future_covariates(pd.Timestamp('2025-01-31'), pd.Timestamp('2024-01-31'))


class TestTransforms:
    def test_log_roundtrip(self):
        series = make_series(24)
        restored = from_log_space(to_log_space(series))
        np.testing.assert_allclose(restored.values().flatten(), series.values().flatten(), rtol=1e-9)

    def test_log_handles_zero(self):
        index = pd.date_range('2020-01-31', periods=3, freq='ME')
        series = TimeSeries.from_series(pd.Series([0.0, 5.0, 10.0], index=index))
        assert np.all(np.isfinite(to_log_space(series).values()))

    def test_negative_values_rejected(self):
        index = pd.date_range('2020-01-31', periods=2, freq='ME')
        with pytest.raises(ValueError):
            to_log_space(TimeSeries.from_series(pd.Series([-1.0, 5.0], index=index)))

    def test_smearing_correction_raises_the_estimate(self):
        series = to_log_space(make_series(12))
        assert from_log_space(series, sigma=0.5).values().sum() > from_log_space(series).values().sum()

    def test_damping_shrinks_an_extrapolated_trend(self):
        index = pd.date_range('2026-01-31', periods=6, freq='ME')
        forecast = TimeSeries.from_series(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=index))
        damped = damp_forecast_path(forecast, last_observed=0.0, phi=0.9)
        assert damped.values().flatten()[-1] < 6.0
        # the first step is barely touched, later steps increasingly so
        assert damped.values().flatten()[0] == pytest.approx(0.9, abs=1e-9)

    def test_phi_one_is_a_noop(self):
        index = pd.date_range('2026-01-31', periods=3, freq='ME')
        forecast = TimeSeries.from_series(pd.Series([1.0, 2.0, 3.0], index=index))
        np.testing.assert_allclose(damp_forecast_path(forecast, 0.0, phi=1.0).values(), forecast.values())

    def test_damping_in_levels_space_stays_positive(self):
        index = pd.date_range('2026-01-31', periods=4, freq='ME')
        forecast = TimeSeries.from_series(pd.Series([110.0, 130.0, 160.0, 200.0], index=index))
        damped = damp_forecast_path(forecast, last_observed=100.0, phi=0.8, in_log_space=False)
        values = damped.values().flatten()
        assert np.all(values > 0)
        assert values[-1] < 200.0

    def test_invalid_phi_rejected(self):
        index = pd.date_range('2026-01-31', periods=2, freq='ME')
        forecast = TimeSeries.from_series(pd.Series([1.0, 2.0], index=index))
        with pytest.raises(ValueError):
            damp_forecast_path(forecast, 0.0, phi=1.5)

    def test_trim_window(self):
        series = make_series(60)
        assert len(trim_to_window(series, 24)) == 24
        assert len(trim_to_window(series, None)) == 60
        assert len(trim_to_window(series, 999)) == 60


class TestRollingOrigin:
    def test_seasonal_naive_scale(self):
        values = np.arange(24, dtype=float)
        assert seasonal_naive_mae(values) == pytest.approx(12.0)

    def test_constant_series_does_not_divide_by_zero(self):
        assert seasonal_naive_mae(np.ones(24)) == 1.0

    def test_origins_respect_min_train(self):
        backtest = RollingOriginBacktest(horizon=6, min_train=24, max_origins=None)
        origins = backtest.origins_for(make_series(60))
        assert min(origins) >= 24
        assert max(origins) <= 59

    def test_max_origins_keeps_the_most_recent(self):
        backtest = RollingOriginBacktest(horizon=6, min_train=24, max_origins=5)
        origins = backtest.origins_for(make_series(60))
        assert len(origins) == 5
        assert max(origins) == 59

    def test_perfect_forecaster_scores_zero(self):
        series = make_series(60)
        values = series.values().flatten()

        def oracle(train, horizon):
            start = len(train)
            future = values[start : start + horizon]
            index = series.time_index[start : start + len(future)]
            return TimeSeries.from_times_and_values(index, future)

        result = RollingOriginBacktest(horizon=6, min_train=36, max_origins=6).evaluate(series, oracle, 'Oracle')
        assert result.is_valid
        assert result.mase == pytest.approx(0.0, abs=1e-9)

    def test_all_zero_actuals_do_not_crash_the_run(self):
        """
        MAPE is undefined when every actual is zero - real for a quiet CNA. The
        summary log used to format it unconditionally and took the whole pipeline
        down with a TypeError.
        """
        index = pd.date_range('2019-01-31', periods=60, freq='ME')
        series = TimeSeries.from_series(pd.Series([0.0] * 60, index=index))

        def zero_forecast(train, horizon):
            # The final origin has fewer than `horizon` periods left, so size the
            # values to the index rather than assuming a full window.
            start = len(train)
            index = series.time_index[start : start + horizon]
            return TimeSeries.from_times_and_values(index, [0.0] * len(index))

        result = RollingOriginBacktest(horizon=6, min_train=36, max_origins=4).evaluate(series, zero_forecast, 'Quiet')
        assert result.mape is None
        assert result.to_dict()['mape'] is None

    def test_failed_forecasts_are_recorded_not_hidden(self):
        result = RollingOriginBacktest(horizon=6, min_train=36, max_origins=4).evaluate(
            make_series(60), lambda train, horizon: None, 'Broken'
        )
        assert not result.is_valid
        assert result.errors

    def test_beats_naive_is_relative_to_the_scored_baseline(self):
        """MASE > 1 does not mean 'lost to naive' - the baseline is what matters."""
        results = {
            'Good': BacktestResult('Good', n_origins=10, mase=2.1),
            'Bad': BacktestResult('Bad', n_origins=10, mase=3.6),
            'NaiveDrift': BacktestResult('NaiveDrift', n_origins=10, mase=2.7),
        }
        assert mark_naive_baselines(results) == pytest.approx(2.7)
        assert results['Good'].beats_naive is True
        assert results['Bad'].beats_naive is False
        assert results['NaiveDrift'].beats_naive is None

    def test_no_baseline_leaves_verdict_unknown(self):
        results = {'Only': BacktestResult('Only', n_origins=10, mase=2.0)}
        assert mark_naive_baselines(results) is None
        assert results['Only'].beats_naive is None

    def test_ranking_puts_failures_last(self):
        results = {
            'Broken': BacktestResult('Broken'),
            'Best': BacktestResult('Best', n_origins=10, mase=1.0),
            'Worse': BacktestResult('Worse', n_origins=10, mase=2.0),
        }
        assert [r.model_name for r in rank_models(results)] == ['Best', 'Worse', 'Broken']


class TestIntervals:
    @staticmethod
    def residuals(n=40, scale=0.2):
        rng = np.random.default_rng(0)
        return {h: list(rng.normal(0, scale * h**0.5, n)) for h in range(1, 13)}

    def test_bands_bracket_the_point_forecast(self):
        bands = build_intervals(self.residuals())
        low, high = bands.for_horizon(1)['80']
        assert low < 1.0 < high

    def test_bands_widen_with_horizon(self):
        bands = build_intervals(self.residuals())
        width = lambda h: bands.for_horizon(h)['80'][1] - bands.for_horizon(h)['80'][0]  # noqa: E731
        assert width(12) >= width(6) >= width(1)

    def test_95_is_wider_than_80(self):
        bands = build_intervals(self.residuals())
        f = bands.for_horizon(6)
        assert f['95'][0] <= f['80'][0] and f['95'][1] >= f['80'][1]

    def test_coverage_is_near_nominal(self):
        residuals = self.residuals(n=200)
        coverage = validate_coverage(residuals, build_intervals(residuals))
        assert coverage['80']['calibrated']
        assert coverage['95']['calibrated']

    def test_no_residuals_yields_no_bands(self):
        bands = build_intervals({})
        assert bands.factors == {}
        assert apply_intervals({'2026-01': 100.0}, bands) == {}

    def test_too_few_residuals_yields_no_bands(self):
        assert build_intervals({1: [0.1, 0.2]}).factors == {}

    def test_applied_intervals_scale_the_point(self):
        bands = build_intervals(self.residuals())
        applied = apply_intervals({'2026-01': 1000.0, '2026-02': 1000.0}, bands)
        assert applied['2026-01']['lower_80'] < 1000 < applied['2026-01']['upper_80']
        assert set(applied['2026-01']) == {'lower_80', 'upper_80', 'lower_95', 'upper_95'}

    def test_horizon_beyond_fitted_range_reuses_the_longest(self):
        bands = build_intervals(self.residuals())
        assert bands.for_horizon(99) == bands.for_horizon(12)

    def test_pooling_selects_named_models(self):
        per_model = {'a': {1: [0.1, 0.2]}, 'b': {1: [0.3]}}
        assert sorted(pooled_residuals(per_model, ['a'])[1]) == [0.1, 0.2]
        assert len(pooled_residuals(per_model)[1]) == 3


class TestCumulativeBand:
    """
    The shaded chart band is computed server-side so the month each cumulative
    step belongs to cannot drift. These pin that alignment.
    """

    @staticmethod
    def band(timeline, step_intervals, measured=None):
        from forecast_constraints import build_cumulative_band

        # A pure function of its inputs, so it needs no configured forecaster
        # (and no cvelistV5 checkout) for a pure-maths test. It lives outside the
        # adapters because both of them draw this chart.
        return build_cumulative_band(timeline, step_intervals, measured)

    def test_band_brackets_the_line(self):
        timeline = [
            {'date': '2026-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2026-09-17T12:00:00Z', 'cumulative_total': 66401},
            {'date': '2026-10-01T00:00:00Z', 'cumulative_total': 70047},
            {'date': '2026-11-01T00:00:00Z', 'cumulative_total': 79445},
        ]
        steps = {
            '2026-09': {'lower_80': 3121, 'upper_80': 5179},
            '2026-10': {'lower_80': 8043, 'upper_80': 14350},
        }
        result = self.band(timeline, steps)
        lower = {e['date']: e['cumulative_total'] for e in result['lower']}
        upper = {e['date']: e['cumulative_total'] for e in result['upper']}

        for entry in timeline:
            assert lower[entry['date']] <= entry['cumulative_total'] <= upper[entry['date']]

    def test_anchor_point_carries_no_uncertainty(self):
        """The anchor is an observed count, not a forecast."""
        timeline = [
            {'date': '2026-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2026-09-17T12:00:00Z', 'cumulative_total': 66401},
            {'date': '2026-10-01T00:00:00Z', 'cumulative_total': 70047},
        ]
        result = self.band(timeline, {'2026-09': {'lower_80': 3121, 'upper_80': 5179}})
        assert result['lower'][1]['cumulative_total'] == 66401
        assert result['upper'][1]['cumulative_total'] == 66401

    def test_step_uses_the_month_it_came_from(self):
        """Sep 17 -> Oct 1 is September's remainder, not October's forecast."""
        timeline = [
            {'date': '2026-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2026-09-17T12:00:00Z', 'cumulative_total': 66401},
            {'date': '2026-10-01T00:00:00Z', 'cumulative_total': 70047},
        ]
        steps = {'2026-09': {'lower_80': 3000, 'upper_80': 5000}, '2026-10': {'lower_80': 0, 'upper_80': 99999}}
        result = self.band(timeline, steps)
        step = 70047 - 66401
        assert result['lower'][2]['cumulative_total'] == 70047 + (3000 - step)
        assert result['upper'][2]['cumulative_total'] == 70047 + (5000 - step)

    def test_year_boundary_resets_accumulated_uncertainty(self):
        timeline = [
            {'date': '2026-12-01T00:00:00Z', 'cumulative_total': 88450},
            {'date': '2026-12-31T23:59:59Z', 'cumulative_total': 97885},
            {'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2027-02-01T00:00:00Z', 'cumulative_total': 9000},
        ]
        steps = {
            '2026-12': {'lower_80': 8000, 'upper_80': 12000},
            '2027-01': {'lower_80': 7000, 'upper_80': 11000},
        }
        result = self.band(timeline, steps)
        lower = {e['date']: e['cumulative_total'] for e in result['lower']}
        assert lower['2027-01-01T00:00:00Z'] == 0
        assert lower['2027-02-01T00:00:00Z'] == 9000 + (7000 - 9000)

    def test_no_intervals_yields_no_band(self):
        assert self.band([{'date': '2026-10-01T00:00:00Z', 'cumulative_total': 1}], {}) == {}

    def test_a_measured_span_is_used_in_place_of_accumulating(self):
        """
        Each point is a running total, so its band is measured on running totals
        rather than added up from the months inside it. Accumulating assumes the
        model errs the same direction every month; the months largely cancel.
        """
        from core.intervals import IntervalBands

        def at(lo, hi):
            b = IntervalBands()
            b.factors = {1: {'80': (lo, hi)}}
            b.max_horizon = 1
            return b

        timeline = [
            {'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2027-02-01T00:00:00Z', 'cumulative_total': 10000},
            {'date': '2027-03-01T00:00:00Z', 'cumulative_total': 20000},
        ]
        measured = {'2027-01': at(0.9, 1.2), '2027-02': at(0.85, 1.3)}
        # Bounds an accumulating band would have produced, far wider.
        steps = {'2027-01': {'lower_80': 2000, 'upper_80': 30000}, '2027-02': {'lower_80': 2000, 'upper_80': 30000}}

        result = self.band(timeline, steps, measured)
        lower = {e['date']: e['cumulative_total'] for e in result['lower']}
        upper = {e['date']: e['cumulative_total'] for e in result['upper']}

        assert lower['2027-02-01T00:00:00Z'] == 9000
        assert upper['2027-02-01T00:00:00Z'] == 12000
        assert lower['2027-03-01T00:00:00Z'] == 17000
        assert upper['2027-03-01T00:00:00Z'] == 26000

    def test_the_chart_closes_where_the_year_figure_says(self):
        """
        The last span of a year IS that year's span, so the chart's year-end and
        the headline are the same measurement. They disagreed once - 2027 read
        109,546-138,059 in the headline against 97,760-215,537 on the chart -
        and the pre-deploy check caught it.
        """
        from core.intervals import IntervalBands
        from forecast_constraints import build_year_projections

        band = IntervalBands()
        band.factors = {1: {'80': (0.9, 1.15)}}
        band.max_horizon = 1

        # Markers run month by month and close on a year-end point, whose span
        # is the whole year - the same span the year figure is measured over.
        timeline = [{'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0}]
        timeline += [{'date': f'2027-{m:02d}-01T00:00:00Z', 'cumulative_total': (m - 1) * 1000} for m in range(2, 13)]
        timeline.append({'date': '2027-12-31T23:59:59Z', 'cumulative_total': 20000})

        chart = self.band(timeline, {}, {f'2027-{m:02d}': band for m in range(1, 13)})
        projection = build_year_projections({}, {'2027-06': 20000}, annual_bands={'2027': band})[2027]

        assert chart['lower'][-1]['cumulative_total'] == projection.lower_80
        assert chart['upper'][-1]['cumulative_total'] == projection.upper_80

    def test_in_january_the_published_days_are_not_scaled(self):
        """
        2027-01-01: the anchor follows the year's own Jan 1 marker, whose month
        is measured in January and never otherwise. The 57 CVEs already out were
        banded as if forecast, and the chart's 2027 year-end disagreed with the
        headline by 6 below and 42 above - a failed daily update.
        """
        from core.intervals import IntervalBands
        from forecast_constraints import build_cumulative_band, build_year_projections

        band = IntervalBands()
        band.factors = {1: {'80': (0.89, 1.74)}}
        band.max_horizon = 1

        now = '2027-01-01T04:56:37Z'
        timeline = [
            {'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': now, 'cumulative_total': 57},
        ]
        timeline += [
            {'date': f'2027-{m:02d}-01T00:00:00Z', 'cumulative_total': 57 + (m - 1) * 1000} for m in range(2, 13)
        ]
        timeline.append({'date': '2027-12-31T23:59:59Z', 'cumulative_total': 57 + 12000})

        measured = {f'2027-{m:02d}': band for m in range(1, 13)}
        chart = build_cumulative_band(timeline, {}, measured, observed_until=now)
        forecasts = {f'2027-{m:02d}': 1000 for m in range(1, 13)}
        projection = build_year_projections(
            {'2027-01': 57}, forecasts, partial_month='2027-01', annual_bands={'2027': band}
        )[2027]

        assert chart['lower'][1]['cumulative_total'] == chart['upper'][1]['cumulative_total'] == 57
        assert chart['lower'][-1]['cumulative_total'] == projection.lower_80
        assert chart['upper'][-1]['cumulative_total'] == projection.upper_80

    def test_in_january_an_accumulated_band_starts_after_the_published_days(self):
        """
        The CNA chart on 2027-01-01, where no span was measured: the step from the
        Jan 1 marker to "now" was banded with the whole month's interval, so
        mitre's 7 published CVEs were drawn inside [194, 443].
        """
        from forecast_constraints import build_cumulative_band

        now = '2027-01-01T15:27:11Z'
        timeline = [
            {'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': now, 'cumulative_total': 7},
            {'date': '2027-02-01T00:00:00Z', 'cumulative_total': 273},
            {'date': '2027-03-01T00:00:00Z', 'cumulative_total': 548},
        ]
        steps = {
            '2027-01': {'lower_80': 194, 'upper_80': 443},
            '2027-02': {'lower_80': 200, 'upper_80': 470},
        }
        result = build_cumulative_band(timeline, steps, {}, observed_until=now)
        lower = {e['date']: e['cumulative_total'] for e in result['lower']}
        upper = {e['date']: e['cumulative_total'] for e in result['upper']}

        assert lower[now] == upper[now] == 7
        for entry in timeline:
            assert lower[entry['date']] <= entry['cumulative_total'] <= upper[entry['date']]

    def test_an_unmeasured_marker_falls_back_to_a_correct_accumulation(self):
        """
        A year measured early and unmeasured at its close must not end on a
        stale offset. It ended on zero - a year-end band of no width, which is
        the same disagreement with the year figure this change exists to fix.
        """
        from core.intervals import IntervalBands

        band = IntervalBands()
        band.factors = {1: {'80': (0.9, 1.1)}}
        band.max_horizon = 1

        timeline = [
            {'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2027-02-01T00:00:00Z', 'cumulative_total': 10000},
            {'date': '2027-03-01T00:00:00Z', 'cumulative_total': 20000},
        ]
        steps = {
            '2027-01': {'lower_80': 8000, 'upper_80': 13000},
            '2027-02': {'lower_80': 8000, 'upper_80': 13000},
        }
        # Measured for the first marker only; the second has to accumulate both
        # months, not just the one it saw.
        result = self.band(timeline, steps, {'2027-01': band})
        lower = {e['date']: e['cumulative_total'] for e in result['lower']}
        upper = {e['date']: e['cumulative_total'] for e in result['upper']}

        assert lower['2027-03-01T00:00:00Z'] == 20000 + (8000 - 10000) * 2
        assert upper['2027-03-01T00:00:00Z'] == 20000 + (13000 - 10000) * 2
        assert lower['2027-03-01T00:00:00Z'] < 20000 < upper['2027-03-01T00:00:00Z']

    def test_the_pre_deploy_check_passes_on_what_the_adapter_builds(self):
        """
        The failure this change fixes only appeared when the pipeline ran, because
        PR CI runs lint and tests and not the pipeline. So run the actual
        pre-deploy check here, over structures built the way the adapter builds
        them, and catch the next one before it reaches main.
        """
        import sys
        from pathlib import Path as _Path

        sys.path.insert(0, str(_Path(__file__).parent.parent / 'code' / 'scripts'))

        from core.intervals import IntervalBands
        from forecast_constraints import build_year_projections
        from validate_forecast_data import check_cumulative_band

        band = IntervalBands()
        band.factors = {1: {'80': (0.88, 1.18)}}
        band.max_horizon = 1

        timeline = [{'date': '2027-01-01T00:00:00Z', 'cumulative_total': 0}]
        timeline += [{'date': f'2027-{m:02d}-01T00:00:00Z', 'cumulative_total': (m - 1) * 1000} for m in range(2, 13)]
        timeline.append({'date': '2027-12-31T23:59:59Z', 'cumulative_total': 12000})

        measured = {f'2027-{m:02d}': band for m in range(1, 13)}
        chart = self.band(timeline, {}, measured)
        projections = build_year_projections({}, {'2027-06': 12000}, annual_bands={'2027': band})

        data = {
            'cumulative_band': chart,
            'cumulative_timelines': {'Ensemble_cumulative': timeline},
            'yearly_forecast_totals': {'2027': {'Ensemble': projections[2027].to_dict()}},
        }
        failures = []
        check_cumulative_band(data, failures)
        assert failures == [], failures

    def test_adapter_timeline_and_year_figure_round_the_same_way(self):
        """
        The test above hands both paths whole numbers, so it could not see that
        the adapter's timeline summed unrounded months and rounded once while
        the year figure rounds each month and sums. Fractional forecasts made
        the two drift by a CVE or two, the band factor scaled the drift past
        the check's tolerance, and most nightly deploys from 2026-09-29 on
        failed. Build both through the adapter's own methods with forecasts
        whose rounding drifts.
        """
        import logging
        import sys
        from datetime import datetime, timezone
        from pathlib import Path as _Path

        sys.path.insert(0, str(_Path(__file__).parent.parent / 'code' / 'scripts'))

        from adapters.cve_adapter import ENSEMBLE_KEY, CVEForecaster
        from core.base_forecaster import ForecastResult
        from core.intervals import IntervalBands
        from validate_forecast_data import check_cumulative_band

        band = IntervalBands()
        band.factors = {1: {'80': (0.91, 1.41)}}
        band.max_horizon = 1

        fc = CVEForecaster.__new__(CVEForecaster)
        fc.logger = logging.getLogger('test')
        fc.current_datetime = datetime(2026, 11, 1, 3, 44, tzinfo=timezone.utc)
        # Nothing of November published yet, so the nowcast keeps the full month.
        fc.current_month_progress = lambda: ('2026-11', 0.0, 0.0)
        fc.monthly_actuals = lambda complete_only=True: {f'2026-{m:02d}': 9000.0 for m in range(1, 11)}

        months = ['2026-11', '2026-12'] + [f'2027-{m:02d}' for m in range(1, 13)]
        # Every month rounds down by 0.4, so twelve of them drift by about five.
        values = {f'{m}-15': 15000.4 + i for i, m in enumerate(months)}
        forecasts = {ENSEMBLE_KEY: ForecastResult(forecast_values=values, model_name=ENSEMBLE_KEY)}

        # The real annual_bands carries both span names, years and running totals.
        fc.annual_bands = {key: band for key in ['2026', '2027'] + months}

        actuals_base = 9000 * 10
        timelines = fc._generate_cumulative_timelines(forecasts, actuals_base)
        timeline = timelines[f'{ENSEMBLE_KEY}_cumulative']
        chart = self.band(timeline, {}, fc.annual_bands)
        yearly = fc._calculate_yearly_totals(forecasts, {})

        closes = {e['date'][:4]: e['cumulative_total'] for e in timeline if e['date'].endswith('12-31T23:59:59Z')}
        assert closes == {y: yearly[y][ENSEMBLE_KEY]['total'] for y in ('2026', '2027')}

        data = {
            'cumulative_band': chart,
            'cumulative_timelines': timelines,
            'yearly_forecast_totals': yearly,
        }
        failures = []
        check_cumulative_band(data, failures)
        assert failures == [], failures

    def test_published_months_carry_no_model_error(self):
        """The year-to-date already out is fact; only the forecast part is banded."""
        from core.intervals import IntervalBands

        band = IntervalBands()
        band.factors = {1: {'80': (0.5, 2.0)}}
        band.max_horizon = 1

        timeline = [
            {'date': '2026-01-01T00:00:00Z', 'cumulative_total': 0},
            {'date': '2026-09-17T12:00:00Z', 'cumulative_total': 66401},
            {'date': '2026-10-01T00:00:00Z', 'cumulative_total': 70401},
        ]
        result = self.band(timeline, {}, {'2026-09': band})
        # 66,401 is published; only the 4,000 forecast on top of it moves.
        assert result['lower'][2]['cumulative_total'] == 66401 + 2000
        assert result['upper'][2]['cumulative_total'] == 66401 + 8000
