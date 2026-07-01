"""Module to contain example algorithms for processing data."""

import pandas as pd

from socialrhythms.schemas.sample import StandardizedSample, StandardSampleType


def count_steps(data: pd.DataFrame) -> str:
    """Count the number of steps in the step data."""
    # Filter the data to only include the step data
    step_data = data[data["sample_type"] == "steps"]

    # Sum the values in the step data
    total_steps = step_data["value"].sum()  # pyright: ignore[reportUnknownMemberType]

    return f"Total steps: {total_steps}"


def count_steps_from_class_data(data: list[StandardizedSample]) -> str:
    """Count the number of steps in the step data."""
    # Filter the data to only include the step data
    step_data = [
        sample for sample in data if sample.sample_type == StandardSampleType.STEPS
    ]

    # Sum the values in the step data
    total_steps = sum(sample.value for sample in step_data)
    return f"Total steps: {total_steps}"
