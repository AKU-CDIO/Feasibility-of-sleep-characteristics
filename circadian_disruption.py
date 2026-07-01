"""Function to compute three measures of circadina disruption (DLMO-sleep misalignment, HRmin-sleep misalignment, and DLMO-HRmin misalignment)."""

from datetime import datetime

import numpy as np
import pandas as pd


def compute_circadian_disruption_measures(LSKFoutputs, SLEEPoutputs):
    """This function computes three measures of the circadina disruption:
    DLMO-sleep misalignment, HRmin-sleep misalignment, and DLMO-HRmin misalignment.

    Inputs
    ▪ LSKFoutputs: The outputs of the function 'LSKF_circadian'.
    ▪ SLEEPoutputs: The outputs of the function 'sleep_outputs'.

    Outputs
    ▪ lskf_sleep_mis: The misaligment between DLMO and the midpoint of sleep, the misalignment between the time of the circadian minimum in heart rate and the midpoint of sleep.
    ▪ lskf_mis: The internal misalignment level estimated over days.

    Information about input and output type.
    ▪ LSKFoutputs: pandas.core.frame.DataFrame.
    ▪ SLEEPoutputs: pandas.core.frame.DataFrame.
    ▪ skf_sleep_mis: pandas.core.frame.DataFrame.
    ▪ lskf_mis: pandas.core.frame.DataFrame.
    """
    # Extract relevant columns from the LSKFoutputs and SLEEP outputs.
    lskf_corr_phase = np.array(LSKFoutputs["weighted_phase_estimate"])
    lskf_pred_phase = np.array(LSKFoutputs["unweighted_phase_estimate"])
    lskf_pred_error = np.array(LSKFoutputs["unweighted_phase_error"])
    hr_phase = np.array(LSKFoutputs["heart_rate_phase_estimate"])
    sleep_midpoint = np.array(SLEEPoutputs["sleep_midpoint_time"]).astype(float)
    lskf_date = LSKFoutputs["date"]
    sleep_date = SLEEPoutputs["main_sleep_offset_date"]

    # Initialize lists for numeric representations and date strings
    lskf_corr_phase_num = []
    lskf_pred_phase_num = []
    hr_phase_num = []
    lskf_date_str = []
    sleep_midpoint_date_str = []

    # Convert time strings to numeric representations and handle NaN values
    for time_str in lskf_corr_phase:
        if not pd.isnull(time_str):  # Check for NaN values
            time_obj = datetime.strptime(time_str, "%H:%M")
            numeric_representation = time_obj.hour + time_obj.minute / 60
            lskf_corr_phase_num.append(numeric_representation)
        else:
            lskf_corr_phase_num.append(np.nan)
            # lskf_corr_phase_num.append(None)

    for time_str in lskf_pred_phase:
        if not pd.isnull(time_str):  # Check for NaN values
            time_obj = datetime.strptime(time_str, "%H:%M")
            numeric_representation = time_obj.hour + time_obj.minute / 60
            lskf_pred_phase_num.append(numeric_representation)
        else:
            lskf_pred_phase_num.append(np.nan)
            # lskf_pred_phase_num.append(None)

    for time_str in hr_phase:
        if not pd.isnull(time_str):  # Check for NaN values
            time_obj = datetime.strptime(time_str, "%H:%M")
            numeric_representation = time_obj.hour + time_obj.minute / 60
            hr_phase_num.append(numeric_representation)
        else:
            hr_phase_num.append(np.nan)
            # hr_phase_num.append(None)

    for date in lskf_date:
        lskf_date_str.append(str(date)[0:10])

    for date in sleep_date:
        sleep_midpoint_date_str.append(date[0:10])

    # Convert lists to numpy arrays.
    lskf_corr_phase_num = np.array(lskf_corr_phase_num)
    lskf_pred_phase_num = np.array(lskf_pred_phase_num)
    hr_phase_num = np.array(hr_phase_num)
    lskf_date_str = np.array(lskf_date_str)
    sleep_midpoint_date_str = np.array(sleep_midpoint_date_str)

    # Set reference angle for calculations.
    ref_angle = 1

    # Initialize lists for misalignments and corresponding dates.
    DLMO_sleep_mis = []
    HRmin_sleep_mis = []
    lskf_sleep_date_str = []

    # Calculate the DLMO-sleep and HRmin-sleep misalignments
    for i in range(len(sleep_midpoint_date_str)):
        for j in range(len(lskf_date_str)):
            if sleep_midpoint_date_str[i] == lskf_date_str[j]:
                DLMO_sleep_mis.append(
                    (lskf_corr_phase_num[j] - ref_angle) - sleep_midpoint[i]
                )
                HRmin_sleep_mis.append(hr_phase_num[j] - sleep_midpoint[i])
                lskf_sleep_date_str.append(sleep_midpoint_date_str[i])

    # Convert lists to numpy arrays.
    DLMO_sleep_mis = np.array(DLMO_sleep_mis)
    HRmin_sleep_mis = np.array(HRmin_sleep_mis)
    lskf_sleep_date_str = np.array(lskf_sleep_date_str)

    # re-align the data, consdiering the circular nature of time.
    re_DLMO_sleep_mis = []
    re_HRmin_sleep_mis = []
    for i in range(len(DLMO_sleep_mis)):
        DLMO_sleep_element = DLMO_sleep_mis[i]
        HRmin_sleep_element = HRmin_sleep_mis[i]

        if DLMO_sleep_element > 12:
            re_DLMO_sleep_mis.append(DLMO_sleep_element - 24)
        elif DLMO_sleep_element < -12:
            re_DLMO_sleep_mis.append(DLMO_sleep_element + 24)
        else:
            re_DLMO_sleep_mis.append(DLMO_sleep_element)

        if HRmin_sleep_element > 12:
            re_HRmin_sleep_mis.append(HRmin_sleep_element - 24)
        elif HRmin_sleep_element < -12:
            re_HRmin_sleep_mis.append(HRmin_sleep_element + 24)
        else:
            re_HRmin_sleep_mis.append(HRmin_sleep_element)

    DLMO_sleep_mis = np.array(re_DLMO_sleep_mis)
    HRmin_sleep_mis = np.array(re_HRmin_sleep_mis)

    # Calculate the DLMO-HRmin misalignments and re-align them.
    DLMO_HRmin_mis = (lskf_pred_phase_num - ref_angle) - hr_phase_num

    re_DLMO_HRmin_mis = []

    for element in DLMO_HRmin_mis:
        if pd.isnull(element):
            re_DLMO_HRmin_mis.append(np.nan)
        elif element > 12:
            re_DLMO_HRmin_mis.append(element - 24)
        elif element < -12:
            re_DLMO_HRmin_mis.append(element + 24)
        else:
            re_DLMO_HRmin_mis.append(element)

    lskf_pred_error[np.where(pd.isnull(lskf_pred_error))[0]] = np.nan
    DLMO_HRmin_mis = np.array(re_DLMO_HRmin_mis) / lskf_pred_error

    # Define column names for DataFrame.
    lskf_sleep_column = ["date", "dlmo-sleep_misalignment", "hrmin-sleep_misalignment"]
    lskf_column = ["date", "dlmo-hrmin_misalignment"]

    # Convert np.nan values to None for consistency
    # DLMO_sleep_mis[np.where(pd.isna(DLMO_sleep_mis))[0]] = None
    # HRmin_sleep_mis[np.where(pd.isna(HRmin_sleep_mis))[0]] = None
    # DLMO_HRmin_mis[np.where(pd.isna(DLMO_HRmin_mis))[0]] = None

    # DLMO_sleep_mis[np.where(pd.isna(DLMO_sleep_mis) | (DLMO_sleep_mis == 'nan'))[0]] = None
    # HRmin_sleep_mis[np.where(pd.isna(HRmin_sleep_mis) | (HRmin_sleep_mis == 'nan'))[0]] = None
    # DLMO_HRmin_mis[np.where(pd.isna(DLMO_HRmin_mis) | (DLMO_HRmin_mis == 'nan'))[0]] = None

    # Create DataFrames.
    lskf_sleep_mis = pd.DataFrame(
        np.column_stack((lskf_sleep_date_str, DLMO_sleep_mis, HRmin_sleep_mis)),
        columns=lskf_sleep_column,
    )

    lskf_mis = pd.DataFrame(
        np.column_stack((lskf_date_str, DLMO_HRmin_mis)), columns=lskf_column
    )

    # Convert NaN values to None type
    lskf_sleep_mis["dlmo-sleep_misalignment"] = lskf_sleep_mis[
        "dlmo-sleep_misalignment"
    ].apply(lambda x: None if pd.isnull(x) else x)
    lskf_sleep_mis["hrmin-sleep_misalignment"] = lskf_sleep_mis[
        "hrmin-sleep_misalignment"
    ].apply(lambda x: None if pd.isnull(x) else x)
    lskf_mis["dlmo-hrmin_misalignment"] = lskf_mis["dlmo-hrmin_misalignment"].apply(
        lambda x: None if pd.isnull(x) else x
    )

    # lskf_sleep_mis["dlmo-sleep_misalignment"] = lskf_sleep_mis["dlmo-sleep_misalignment"].apply(lambda x: None if x == 'nan' else x)
    # lskf_sleep_mis["hrmin-sleep_misalignment"] = lskf_sleep_mis["hrmin-sleep_misalignment"].apply(lambda x: None if x == 'nan' else x)
    # lskf_mis["dlmo-hrmin_misalignment"] = lskf_mis["dlmo-hrmin_misalignment"].apply(lambda x: None if x == 'nan' else x)

    return lskf_sleep_mis, lskf_mis
