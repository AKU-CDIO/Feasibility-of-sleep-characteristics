"""Circadian analysis preprocessing functions."""

from datetime import datetime
from itertools import groupby

import numpy as np
import pandas as pd


def get_dummy_sleep_data(sleep_col):
    dummy_sleep = pd.DataFrame(columns=sleep_col)
    dummy_sleep["value"] = [1]
    dummy_sleep["start_date"] = datetime(1970, 1, 1, 1, 1, 1, 1)
    dummy_sleep["end_date"] = datetime(1970, 1, 1, 1, 1, 1, 1)

    return dummy_sleep


def heart_rate_data_preprocessing(heart_rate):
    """This function is designed for preprocessing heart rate data, preparing it to be a suitable input for codes related to circadian rhythm analysis.

    Inputs
    ▪ heart_rate: See the example heart rate data imported in 'Circadian_Rhythms_main_v1.ipynb'.

    Outputs
    ▪ output: The preproceed heart rate data

     Information about input and output type
    ▪ heart_rate: pandas.core.frame.DataFrame. See the example heart rate data imported in 'Circadian_Rhythms_main_v1.ipynb' for details of the type of each element.
    ▪ output: pandas.core.frameDataFrame. This consists of the two columns. The first column represents the measurement time, recorded in Unix Local Time, and the second column represents the heart rate value (bpm).
    """
    # Extract key hear rate information from the raw heart rate data collected from wearables.
    hr_value = np.array(heart_rate["value"])
    hr_start_date = heart_rate["start_date"]
    hr_end_date = heart_rate["end_date"]
    # hr_time_zone = heart_rate["time_zone"]

    hr_time_stamps1 = []
    hr_time_stamps2 = []
    hr_time_offset_set = []

    for date in hr_start_date:
        timestamp_seconds = int(date.timestamp())
        # timestamp_seconds = int(date)

        hr_time_stamps1.append(timestamp_seconds)

    for date in hr_end_date:
        timestamp_seconds = int(date.timestamp())
        # timestamp_seconds = int(date)
        hr_time_stamps2.append(timestamp_seconds)

    # for time_string in hr_time_zone:
    #     time_offset = timedelta(
    #         hours=int(time_string[:3]), minutes=int(time_string[4:])
    #     )
    #     time_offset_seconds = int(time_offset.total_seconds())
    #     hr_time_offset_set.append(time_offset_seconds)

    hr_time_stamps1 = np.array(hr_time_stamps1)
    hr_time_stamps2 = np.array(hr_time_stamps2)
    hr_time_offset_set = np.array(hr_time_offset_set)

    # Preprocess heart rate data
    # Check the 'start_date' and the 'end_date' are equal. If they are, perform data preprocessing to create a two-column format.
    if np.array_equal(hr_time_stamps1, hr_time_stamps2):
        p_hr_data = np.column_stack((hr_time_stamps1, hr_value))
        p_hr_data = np.array(sorted(p_hr_data, key=lambda x: x[0]))

        if len(p_hr_data[:, 0]) != len(np.unique(p_hr_data[:, 0])):
            hr_grouping = [
                list(group) for key, group in groupby(p_hr_data, key=lambda x: x[0])
            ]
            p_hr_data = []

            for i in range(len(hr_grouping)):
                group = np.array(hr_grouping[i])
                gtime = group[0, 0]
                gvalue = np.max(group[:, 1])
                p_hr_data.append(np.array([gtime, gvalue]))

            p_hr_data = np.array(p_hr_data)
            p_hr_data = np.array(sorted(p_hr_data, key=lambda x: x[0]))

        output = pd.DataFrame(
            p_hr_data, columns=["UNIX Local Time", "Heart rate (bpm)"]
        )

    else:
        output = "The heart rate data format is not suitable: start_date and end_date are not equal"

    return output


def step_data_preprocessing(step_count):
    """This function is designed for preprocessing step data, preparing it to be a suitable input for codes related to circadian rhythm analysis.

    Inputs
    ▪ step_count: See the example step data imported in 'Circadian_Rhythms_main_v1.ipynb'.

    Outputs
    ▪ output: The preproceed step data

     Information about input and output type
    ▪ step_count: pandas.core.frame.DataFrame. See the example step data imported in 'Circadian_Rhythms_main_v1.ipynb' for details of the type of each element.
    ▪ output: pandas.core.frameDataFrame. This consists of the two columns. The first column represents the measurement time, recorded in Unix Local Time, and the second column represents the step count value (steps/min).
    """
    # Extract key step count information from the raw step count data collected from wearables and smartphones.
    step_value = np.array(step_count["value"])
    step_start_date = step_count["start_date"]
    step_end_date = step_count["end_date"]
    # step_time_zone = step_count["time_zone"]
    # step_device_type = step_count["device_name"]
    step_device_type = []

    step_time_stamps1 = []
    step_time_stamps2 = []
    step_time_offset_set = []
    step_device = []

    for date in step_start_date:
        timestamp_seconds = int(date.timestamp())
        # timestamp_seconds = int(date)

        step_time_stamps1.append(timestamp_seconds)

    for date in step_end_date:
        timestamp_seconds = int(date.timestamp())
        # timestamp_seconds = int(date)
        step_time_stamps2.append(timestamp_seconds)

    # for time_string in step_time_zone:
    #     time_offset = timedelta(
    #         hours=int(time_string[:3]), minutes=int(time_string[4:])
    #     )
    #     time_offset_seconds = int(time_offset.total_seconds())
    #     step_time_offset_set.append(time_offset_seconds)

    for device in step_device_type:
        step_device.append(device)

    step_time_stamps1 = np.array(step_time_stamps1)
    step_time_stamps2 = np.array(step_time_stamps2)
    step_time_offset_set = np.array(step_time_offset_set)
    step_device = np.array(step_device)
    step_device = np.array(
        ["".join(step_device[i].lower().split()) for i in range(len(step_device))]
    )
    step_device = np.array(
        [step_device[i].replace("_", "") for i in range(len(step_device))]
    )

    device_names = np.unique(step_device)

    # Preprocess step data
    # Check if there is data collected using an Apple Watch.
    # If the apple watch data exists, conduct the following.
    if len(np.where(device_names == "applewatch")[0]) == 1:
        # Subgroup the apple watch data.
        apple_watch_indice = np.where(step_device == "applewatch")[0]
        apple_watch_data = np.column_stack(
            (
                step_time_stamps1[apple_watch_indice],
                step_time_stamps2[apple_watch_indice],
                step_value[apple_watch_indice],
            )
        )
        apple_watch_data = np.array(sorted(apple_watch_data, key=lambda x: x[0]))

        # Soubgroup the remaining data.
        other_indice = np.where(step_device != "applewatch")[0]
        other_data = np.column_stack(
            (
                step_time_stamps1[other_indice],
                step_time_stamps2[other_indice],
                step_value[other_indice],
            )
        )
        other_data = np.array(sorted(other_data, key=lambda x: x[0]))

        # Preprocess the apple watch data using the function 'step_preprocessor' described below.
        p_apple_watch_data = step_preprocessor(apple_watch_data)

        # Check whether the data collected using devices other than the Apple Watch exists.
        # If it exists, proceed with the following.
        if len(other_data) > 0:
            p_other_data = step_preprocessor(other_data)

            # Check the presence of overlaps between the apple watch and other data
            # Combine step data from apple watch with data from other devices
            # Perform data preprocessing as necessary
            p_step_count_data = []
            time1 = p_apple_watch_data[:, 0]
            time2 = p_other_data[:, 0]
            intersection = np.intersect1d(time1, time2)

            # If there are no overlaps between the Apple Watch and other data, proceed with the following.
            if len(intersection) == 0:
                p_step_count_data = np.vstack((p_apple_watch_data, p_other_data))
                sorted_indices = np.argsort(p_step_count_data[:, 0])
                p_step_count_data = p_step_count_data[sorted_indices]
            # If there are, please proceed with the following. We more trust the Apple Watch data (i.e., the smart watch data) than the other data.
            else:
                non_overlapping_indice = ~np.isin(time2, time1)
                p_step_count_data = np.vstack(
                    (p_apple_watch_data, p_other_data[non_overlapping_indice])
                )
                sorted_indices = np.argsort(p_step_count_data[:, 0])
                p_step_count_data = p_step_count_data[sorted_indices]
        # If all the step data were collected using the Apple Watch, proceed with the following.
        else:
            p_step_count_data = p_apple_watch_data
            sorted_indices = np.argsort(p_step_count_data[:, 0])
            p_step_count_data = p_step_count_data[sorted_indices]

    # If there is no the apple watch data, coduct the following to preprocess the step data.
    else:
        other_data = np.column_stack((step_time_stamps1, step_time_stamps2, step_value))
        other_data = np.array(sorted(other_data, key=lambda x: x[0]))
        p_step_count_data = step_preprocessor(other_data)

    # Create the output pandas Dataframe and return it.
    output = pd.DataFrame(
        p_step_count_data, columns=["UNIX Local Time", "Step count (steps/min)"]
    )
    return output


def step_preprocessor(step_data):
    """This function is used in the main function for preprocessing the step data, 'step_data_preprocessing'.
    It converts the step data from a three-column format to a two-column format.

    Inputs
    ▪ step_count: The step data in a three-column format.

    Outputs
    ▪ output: p_step_data: The step data in a two-colunm format.

     Information about input and output type
    ▪ step_count: Nx3 numpy array. The type of each element is float. Specifically, the elements in the first and second columns are of type float, while the elements in the third column are of type numpy.float64.
    ▪ p_step_data: Nx2 numpy array. The type of each element is float.
    """
    p_step_data = []
    for data in step_data:
        # The internval between start time and end time.
        seconds_in_interval = (
            np.array(
                list(range(int(np.ceil(data[0] / 60)), int(np.floor(data[1] / 60) + 1)))
            )
            * 60
        )

        # If the interval is non-empty, proceed with the following.
        if len(seconds_in_interval) > 0:
            # Compute the step count (steps/min)
            if data[0] < data[1]:
                avg_step_value = (data[2] / ((data[1] - data[0]) / 60)) * np.ones(
                    len(seconds_in_interval)
                )
            else:
                avg_step_value = data[2] * np.ones(
                    len(seconds_in_interval)
                    )

            # Concatenate the time interval and the step count.
            result_array = np.column_stack((seconds_in_interval, avg_step_value))

            # Append the concatenated array to the output 'p_step_data'.
            if len(p_step_data) == 0:
                p_step_data = result_array
            else:
                p_step_data = np.vstack((p_step_data, result_array))

    # Sort the output array in ascending order.
    p_step_data = np.array(sorted(p_step_data, key=lambda x: x[0]))

    # If there are duplicates in time, take the maximum value among the corresponding step count values, following the previous work, Walch et al., Sleep 2019.
    # Note that this procedure is requried because the step data can be collected more tha one devices and their step count values can be different.
    if len(p_step_data[:, 0]) != len(np.unique(p_step_data[:, 0])):
        step_grouping = [
            list(group) for key, group in groupby(p_step_data, key=lambda x: x[0])
        ]
        p_step_data = []

        for i in range(len(step_grouping)):
            group = np.array(step_grouping[i])
            gtime = group[0, 0]
            gvalue = np.max(group[:, 1])
            p_step_data.append(np.array([gtime, gvalue]))

        p_step_data = np.array(p_step_data)

    # Sort the output array in asceding order.
    p_step_data = np.array(sorted(p_step_data, key=lambda x: x[0]))

    return p_step_data


def sleep_data_preprocessing(sleep):
    """This function is designed for preprocessing sleep data, preparing it to be a suitable input for codes related to circadian rhythm analysis.

    Inputs
    ▪ sleep: See the example step data imported in 'Circadian_Rhythms_main_v1.ipynb'.

    Outputs
    ▪ output: The preproceed sleep data

     Information about input and output type
    ▪ sleep: pandas.core.frame.DataFrame. See the example sleep data imported in 'Circadian_Rhythms_main_v1.ipynb' for details of the type of each element.
    ▪ output: pandas.core.frameDataFrame. This consists of the two columns. The first column represents the measurement time, recorded in Unix Local Time, and the second column represents sleep state (i.e., 0 represents awake state and 1 represents asleep state).
    """
    # Extract key sleep information from the raw sleep data collected from wearables and smartphones.
    numeric_stages = []
    for i in range(len(sleep)):
        stage = sleep["value"].iloc[i]

        if stage == "restless":
            numeric_stages.append(0)
        elif stage == "asleep":
            numeric_stages.append(1)
        elif stage == "awake" or stage == "wake":
            numeric_stages.append(2)
        elif stage == "light":
            numeric_stages.append(3)
        elif stage == "deep":
            numeric_stages.append(4)
        elif stage == "rem":
            numeric_stages.append(5)
        else:
            numeric_stages.append(6)

    sleep["value"] = numeric_stages
    sleep_value = np.array(sleep["value"])
    sleep_start_date = sleep["start_date"]
    sleep_end_date = sleep["end_date"]
    # sleep_time_zone = sleep["time_zone"]

    sleep_time_stamps1 = []
    sleep_time_stamps2 = []
    sleep_time_offset_set = []

    for date in sleep_start_date:
        timestamp_seconds = int(date.timestamp())
        # timestamp_seconds = int(date)
        sleep_time_stamps1.append(timestamp_seconds)

    for date in sleep_end_date:
        timestamp_seconds = int(date.timestamp())
        # timestamp_seconds = int(date)
        sleep_time_stamps2.append(timestamp_seconds)

    # for time_string in sleep_time_zone:
    #     time_offset = timedelta(
    #         hours=int(time_string[:3]), minutes=int(time_string[4:])
    #     )
    #     time_offset_seconds = int(time_offset.total_seconds())
    #     sleep_time_offset_set.append(time_offset_seconds)

    sleep_time_stamps1 = np.array(sleep_time_stamps1)
    sleep_time_stamps2 = np.array(sleep_time_stamps2)
    # sleep_time_offset_set = np.array(sleep_time_offset_set)

    # Concatenate the start dates, the end dates, and sleep values
    sleep_data = np.column_stack((sleep_time_stamps1, sleep_time_stamps2, sleep_value))

    # Sort the concatenated array in ascending order of the first column elements.
    sleep_data = np.array(sorted(sleep_data, key=lambda x: x[0]))

    # Preprocess the sleep data using the function 'sleep_preprocessor' described below.
    p_sleep_data = sleep_preprocessor(sleep_data)

    # Create the output pandas DataFrame and return it.
    output = pd.DataFrame(
        p_sleep_data, columns=["UNIX Local Time", "Awake = 0 & Asleep = 1"]
    )
    return output


def sleep_preprocessor(sleep_data):
    """This function is used in the main function for preprocessing the sleep data, 'sleep_data_preprocessing'.
    It converts the sleep data from a three-column format to a two-column format.

    Inputs
    ▪ sleep_data: The sleep data in a three-column format.

    Outputs
    ▪ p_sleep_data: p_step_data: The step data in a two-colunm format.

     Information about input and output type
    ▪ step_count: Nx3 numpy array. The type of each element is float. Specifically, the elements in the first and second columns are of type float, while the elements in the third column are of type numpy.float64.
    ▪ p_sleep_data: Nx2 numpy array. The type of elements in the first column is float, and that in the second column is integer.
    """
    p_sleep_data = []
    for data in sleep_data:
        # The internval between start time and end time.
        seconds_in_interval = (
            np.array(
                list(range(int(np.ceil(data[0] / 60)), int(np.floor(data[1] / 60) + 1)))
            )
            * 60
        )

        # If the internval is non-empty, proceed with the following.
        if len(seconds_in_interval) > 0:
            # Create an array of sleep values corresopnding to the time interval.
            sleep_values = data[2] * np.ones(len(seconds_in_interval))

            # Concatenate the time points and the corresponding sleep values.
            result_array = np.column_stack((seconds_in_interval, sleep_values))

            # Append the concateneated array to the output array.
            if len(p_sleep_data) == 0:
                p_sleep_data = result_array
            else:
                p_sleep_data = np.vstack((p_sleep_data, result_array))

    # Sort the array in ascending order of the first column elements.
    p_sleep_data = np.array(sorted(p_sleep_data, key=lambda x: x[0]))

    # If there are duplicates in time, proceed with the following.
    # Note that this procesure is needed because the data can be collected more than one device and their sleep values can be different.
    if len(p_sleep_data[:, 0]) != len(np.unique(p_sleep_data[:, 0])):
        sleep_grouping = [
            list(group) for key, group in groupby(p_sleep_data, key=lambda x: x[0])
        ]
        p_sleep_data = []

        for i in range(len(sleep_grouping)):
            group = np.array(sleep_grouping[i])
            gtime = group[0, 0]

            # If there are sleep values are not equal to 2 representing the awake state, proceed the following.
            if len(np.where(group[:, 1] == 2)[0]) == 0:
                # If there are no in-bed states in the group, the representative sleep value becomes 1.
                if (
                    len(np.where(group[:, 1] == 1)[0]) != 0
                    or len(np.where(group[:, 1] == 3)[0]) != 0
                    or len(np.where(group[:, 1] == 4)[0]) != 0
                    or len(np.where(group[:, 1] == 5)[0]) != 0
                ):
                    gvalue = 1
                # Otherwise, the sleep value becomes zero, representing the in-bed state.
                else:
                    gvalue = 0

            # Otherwise, sleep value is set as 2 (i.e., the awake state).
            else:
                gvalue = 2

            # Append the representative sleep times and values to the array 'p_sleep_data'.
            p_sleep_data.append(np.array([gtime, gvalue]))

        p_sleep_data = np.array(p_sleep_data)

    # Sort the array in the ascending order of the first column elements.
    p_sleep_data = np.array(sorted(p_sleep_data, key=lambda x: x[0]))

    # The awake state is represented as the value of 0, and the asleep state is represetnted as the value of 1.
    pp_sleep_data = []
    for data in p_sleep_data:
        if data[1] == 2:
            pp_sleep_data.append(np.array([data[0], 0]))
        elif data[1] == 1 or data[1] == 3 or data[1] == 4 or data[1] == 5:
            pp_sleep_data.append(np.array([data[0], 1]))

    # Sort the output array in ascending order of the first column elements.
    p_sleep_data = np.array(pp_sleep_data)
    p_sleep_data = np.array(sorted(p_sleep_data, key=lambda x: x[0]))

    return p_sleep_data
