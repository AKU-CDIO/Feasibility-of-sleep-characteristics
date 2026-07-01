"""Circadian rhythm analysis algorithm."""

import numpy as np
import pandas as pd

from .circadian_disruption import (
    compute_circadian_disruption_measures,
)


def reformat_SLEEPoutput(SLEEPoutputs: pd.DataFrame, date_column: np.array):
    onset_date = np.array(SLEEPoutputs["main_sleep_onset_date"])
    offset_date = np.array(SLEEPoutputs["main_sleep_offset_date"])

    assert len(onset_date) == len(offset_date)

    SLEEPoutputs_len = len(onset_date)

    sleepDates = []
    for ij in range(SLEEPoutputs_len):
        # onset = onset_date[ij][0:10]
        # sleepDates.append(onset)

        offset = offset_date[ij][0:10]
        sleepDates.append(offset)

    sleepDates = np.array(sleepDates)

    new_SLEEPoutputs = []
    sleep_columns = [
        "main_sleep_onset_date",
        "main_sleep_offset_date",
        "sleep_midpoint_date",
        "main_sleep_onset_time",
        "main_sleep_offset_time",
        "sleep_midpoint_time",
        "main_sleep_length",
    ]

    totDays = len(date_column)
    for i in range(totDays):
        validIDX = np.where(str(date_column[i])[0:10] == sleepDates)[0]
        if len(validIDX) == 0:
            new_SLEEPoutputs.append([None, None, None, None, None, None, None])
        else:
            new_SLEEPoutputs.append(SLEEPoutputs.iloc[validIDX[0], :].tolist())

    new_SLEEPoutputs = np.array(new_SLEEPoutputs)
    new_SLEEPoutputs = pd.DataFrame(new_SLEEPoutputs, columns=sleep_columns)

    return new_SLEEPoutputs


def reformat_disruption_output(
    LSKF_sleep_mis: pd.DataFrame, LSKF_mis: pd.DataFrame, date_column: np.array
):
    LSKF_sleep_mis_date = np.array(LSKF_sleep_mis["date"])
    LSKF_mis_date = np.array(LSKF_mis["date"])

    new_LSKF_sleep_mis = []
    new_LSKF_mis = []

    LSKF_sleep_mis_columns = [
        "dlmo-sleep_misalignment",
        "hrmin-sleep_misalignment",
    ]

    LSKF_mis_columns = ["dlmo-hrmin_misalignment"]

    totDays = len(date_column)

    for i in range(totDays):
        validIDX = np.where(str(date_column[i])[0:10] == LSKF_sleep_mis_date)[0]
        if len(validIDX) == 0:
            new_LSKF_sleep_mis.append([None, None])
        else:
            new_LSKF_sleep_mis.append(LSKF_sleep_mis.iloc[validIDX[0], 1:].tolist())

    for i in range(totDays):
        validIDX = np.where(str(date_column[i])[0:10] == LSKF_mis_date)[0]
        if len(validIDX) == 0:
            new_LSKF_mis.append([np.nan])
        else:
            new_LSKF_mis.append(LSKF_mis.iloc[validIDX[0], 1:].tolist())

    new_LSKF_sleep_mis = np.array(new_LSKF_sleep_mis)
    new_LSKF_sleep_mis = pd.DataFrame(
        new_LSKF_sleep_mis, columns=LSKF_sleep_mis_columns
    )

    new_LSKF_mis = np.array(new_LSKF_mis)
    new_LSKF_mis = pd.DataFrame(new_LSKF_mis, columns=LSKF_mis_columns)

    return new_LSKF_sleep_mis, new_LSKF_mis


def combine_outputs(
    SLEEPoutputs: pd.DataFrame, LSKFoutputs: pd.DataFrame, ALSMoutputs: pd.DataFrame
):
    date_column = np.array(ALSMoutputs["date"])

    assert np.unique(np.array(ALSMoutputs["date"]) == np.array(LSKFoutputs["date"]))[0]

    totDays = int(len(date_column))
    startDate = date_column[0]
    endDate = date_column[totDays - 1]

    ALSMcolumns = [
        "mean_hr_mesor",
        "uncertainty_of_hr_mesor",
        "mean_hr_amp",
        "uncertainty_of_hr_amp",
        "mean_hr_phase",
        "uncertainty_of_hr_phase",
        "mean_hrps",
        "uncertainty_of_hrps",
        "mean_autocorr",
        "uncertainty_of_autocorr",
        "number_of_data_points",
        "two_day_step_count",
    ]

    LSKFcolumns = [
        "weighted_phase_estimate",
        "weighted_error",
        "heart_rate_phase_estimate",
        "heart_rate_phase_error",
        "unweighted_phase_estimate",
        "unweighted_phase_error",
        "raw_model_phase_estimate",
        "raw_model_phase_error",
    ]

    # Combine output files from ALSM, LSKF, and sleep analysis
    ALSM = ALSMoutputs[ALSMcolumns]
    LSKF = LSKFoutputs[LSKFcolumns]
    

    if is_empty_sleep_output(SLEEPoutputs):
#    if pd.isnull(SLEEPoutputs):
        output = pd.DataFrame(date_column, columns=["datetime"])
        output = output.join(ALSM.set_axis(ALSM.index))
        output = output.join(LSKF.set_axis(LSKF.index))
    else:
        new_SLEEPoutputs = reformat_SLEEPoutput(SLEEPoutputs, date_column)
        output = pd.DataFrame(date_column, columns=["datetime"])
        output = output.join(ALSM.set_axis(ALSM.index))
        output = output.join(LSKF.set_axis(LSKF.index))
        output = output.join(new_SLEEPoutputs.set_axis(new_SLEEPoutputs.index))

        # Also combine results for circadian disruption measures
        lskf_sleep_column = ["dlmo-sleep_misalignment", "hrmin-sleep_misalignment"]
        lskf_column = ["dlmo-hrmin_misalignment"]

        LSKF_sleep_mis, LSKF_mis = compute_circadian_disruption_measures(
            LSKFoutputs, SLEEPoutputs
        )
        LSKF_sleep_mis, LSKF_mis = reformat_disruption_output(
            LSKF_sleep_mis, LSKF_mis, date_column
        )

        output = output.join(LSKF_sleep_mis.set_axis(LSKF_sleep_mis.index))
        output = output.join(LSKF_mis.set_axis(LSKF_mis.index))

    return output


def is_empty_sleep_output(SLEEPoutputs):
    try:
        isEmpty = SLEEPoutputs.empty
    except:
        isEmpty = pd.isnull(SLEEPoutputs)

    return isEmpty