"""Internal validation helpers."""


def _validate_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_range(name: str, value: float, lo: float, hi: float) -> None:
    if value < lo or value > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")


# The core's MAX_DISK_SIGMA (highuvlith_core::source): a uniform disk fill
# takes sigma below it, and above 1 it overfills the pupil.
_MAX_DISK_SIGMA = 64.0


def _validate_disk_sigma(value: float) -> None:
    """``sigma`` of a uniform disk fill, in [0.01, 64)."""
    if not (0.01 <= value < _MAX_DISK_SIGMA):
        raise ValueError(f"sigma must be in [0.01, {_MAX_DISK_SIGMA:g}), got {value}")


def _validate_power_of_two(name: str, value: int) -> None:
    if value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of 2, got {value}")
