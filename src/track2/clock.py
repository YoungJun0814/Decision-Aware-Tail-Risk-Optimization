"""Point-in-time decision and feature-availability contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


def _aware_timestamp(value: object, field: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware.")
    return timestamp


def _monthly_period(value: object, field: str) -> pd.Period:
    try:
        return pd.Period(value, freq="M")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must identify a monthly period.") from exc


@dataclass(frozen=True)
class DecisionEvent:
    """One portfolio decision with an explicit cutoff and later execution."""

    target_period: pd.Period
    signal_cutoff: pd.Timestamp
    decision_time: pd.Timestamp
    execution_time: pd.Timestamp


@dataclass(frozen=True)
class FeatureAvailability:
    """Availability metadata for one feature observation."""

    name: str
    observation_period: pd.Period
    available_at: pd.Timestamp
    source: str

    @classmethod
    def create(
        cls,
        *,
        name: str,
        observation_period: object,
        available_at: object,
        source: str,
    ) -> "FeatureAvailability":
        if not name.strip():
            raise ValueError("Feature name cannot be empty.")
        if not source.strip():
            raise ValueError("Feature source cannot be empty.")
        return cls(
            name=name,
            observation_period=_monthly_period(observation_period, "observation_period"),
            available_at=_aware_timestamp(available_at, "available_at"),
            source=source,
        )


@dataclass(frozen=True)
class DecisionClock:
    """Enforce timestamp and monthly-lag rules at a portfolio decision."""

    timezone: str = "America/New_York"
    minimum_monthly_feature_lag: int = 1

    def event(
        self,
        *,
        target_period: object,
        signal_cutoff: object,
        decision_time: object,
        execution_time: object,
    ) -> DecisionEvent:
        target = _monthly_period(target_period, "target_period")
        cutoff = _aware_timestamp(signal_cutoff, "signal_cutoff")
        decision = _aware_timestamp(decision_time, "decision_time")
        execution = _aware_timestamp(execution_time, "execution_time")

        cutoff_utc = cutoff.tz_convert("UTC")
        decision_utc = decision.tz_convert("UTC")
        execution_utc = execution.tz_convert("UTC")
        if not cutoff_utc < decision_utc:
            raise ValueError("signal_cutoff must be strictly before decision_time.")
        if not decision_utc < execution_utc:
            raise ValueError("decision_time must be strictly before execution_time.")
        local_execution = execution.tz_convert(self.timezone)
        execution_period = pd.Period(
            year=local_execution.year,
            month=local_execution.month,
            freq="M",
        )
        if execution_period < target:
            raise ValueError("execution_time cannot precede target_period.")

        return DecisionEvent(
            target_period=target,
            signal_cutoff=cutoff,
            decision_time=decision,
            execution_time=execution,
        )

    def assert_available(
        self,
        feature: FeatureAvailability,
        event: DecisionEvent,
        *,
        require_monthly_lag: bool = True,
    ) -> None:
        if not feature.available_at.tz_convert("UTC") < event.decision_time.tz_convert("UTC"):
            raise ValueError(
                f"Feature {feature.name!r} was not available strictly before the decision."
            )
        if require_monthly_lag:
            month_lag = event.target_period.ordinal - feature.observation_period.ordinal
            if month_lag < self.minimum_monthly_feature_lag:
                raise ValueError(
                    f"Feature {feature.name!r} has month lag {month_lag}; "
                    f"minimum is {self.minimum_monthly_feature_lag}."
                )

    def assert_all_available(
        self,
        features: Iterable[FeatureAvailability],
        event: DecisionEvent,
        *,
        require_monthly_lag: bool = True,
    ) -> None:
        for feature in features:
            self.assert_available(
                feature,
                event,
                require_monthly_lag=require_monthly_lag,
            )


def causal_asof_join(
    decisions: pd.DataFrame,
    features: pd.DataFrame,
    *,
    decision_time_column: str = "decision_time",
    available_time_column: str = "available_at",
    feature_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Join the latest feature strictly available before each decision.

    Exact timestamp matches are intentionally rejected by ``allow_exact_matches=False``.
    The caller must separately enforce release-period lags for monthly macro/regime data.
    """

    if decision_time_column not in decisions:
        raise KeyError(f"Missing decision timestamp column: {decision_time_column}")
    if available_time_column not in features:
        raise KeyError(f"Missing feature availability column: {available_time_column}")

    left = decisions.copy()
    right = features.copy()
    left[decision_time_column] = pd.to_datetime(left[decision_time_column], utc=True)
    right[available_time_column] = pd.to_datetime(right[available_time_column], utc=True)
    if left[decision_time_column].isna().any():
        raise ValueError("Decision timestamps contain missing or invalid values.")
    if right[available_time_column].isna().any():
        raise ValueError("Feature availability timestamps contain missing or invalid values.")
    if right[available_time_column].duplicated().any():
        raise ValueError("Feature availability timestamps must be unique.")

    if feature_columns is None:
        selected_features = [
            column for column in right.columns if column != available_time_column
        ]
    else:
        selected_features = list(feature_columns)
        missing = [column for column in selected_features if column not in right]
        if missing:
            raise KeyError(f"Missing requested feature columns: {missing}")

    left = left.sort_values(decision_time_column, kind="stable")
    right = right[[available_time_column, *selected_features]].sort_values(
        available_time_column,
        kind="stable",
    )
    joined = pd.merge_asof(
        left,
        right,
        left_on=decision_time_column,
        right_on=available_time_column,
        direction="backward",
        allow_exact_matches=False,
    )
    if (
        joined[available_time_column].notna()
        & (joined[available_time_column] >= joined[decision_time_column])
    ).any():
        raise AssertionError("Causal as-of join admitted a non-causal feature row.")
    return joined
