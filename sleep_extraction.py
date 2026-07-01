"""Functions to extract sleep parameters (e.g., sleep onset, offset, and the midpoint of sleep) of the main sleep from wearable step and sleep data."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd


def check_and_merge_sleep_episodes(steps_sleep_epi, sleep_sleep_epi, M):
    """This function merges overlapping sleep episodes obtained from both step and sleep data.
    Then, it produces a set of non-overlapping merged sleep episodes as output.
    Note that this function is needed due to three reasons:
    1) potential overlap between sleep episodes obtained from step data and those from sleep data;
    2) potential overlap among sleep episodes obtained from step data;
    3) potential overlap among sleep episodes obtained from sleep data.

    Inputs
    ▪ step_sleep_epi: This input represents sleep episodes extracted from step count data. It is presented as an Nx2 array. Each row represent a sleep episode, with the first element indicating the sleep onset time and the second element indicating the sleep offset time.
    ▪ sleep_sleep_epi: This input represents sleep episodes extracted from sleep data, following the same format as the ‘step_sleep_epi’ input.
    ▪ M: This parameter determines whether to merge two sleep episodes.
            If the time gap between two sleep episodes is less than M minutes, they are merged.
            For instance, with M set to 600 seconds (i.e., 10 minutes) and sleep episode 1 = [a1, b1] and sleep episode 2 = [a2, b2], where b1 < a2, if (a2 - b1) is less than 10 minutes, the two sleep episodes are combined into [a1, b2]. In the sleep analysis, the default value of M is 600 seconds (i.e., 10 minutes).

    Outputs
    ▪ p_sleep_segments: A collection of non-overlapping sleep episodes merged from the input sleep episodes obtained from step and sleep data.
                                It follows the same format as the ‘step_sleep_epi’ input.

    Expected inputs and outputs
    ▪ step_sleep_epi: Nx2 array, each element represnts Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))
    ▪ sleep_sleep_epi: Nx2 array, each element represents Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))
    ▪ M: 600 seconds (10 minutes).
    ▪ p_sleep_segments: Nx2 array, each element represnts Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))

    Information about type inputs and outputs
    ▪ steps_sleep_epi: numpy array. The type of each element is integer (int32).
    ▪ sleep_sleep_epi: numpy array. The type of each element is integer (int32).
    ▪ M: integer.
    ▪ p_sleep_segments: numpy array. The type of each element is integer (int32).
    """
    # Check whether sleep episodes obtained from step and sleep data is empty.
    # if both of them are non-empty, proceed with the task directly below.
    # Otherwise, proceed with the task under the else statement.
    if len(steps_sleep_epi) > 0 and len(sleep_sleep_epi) > 0:
        # Merge two Nx2 arrays using vstack, and then sort the merged array based on the values in the first column.
        sleep_segments1 = steps_sleep_epi
        sleep_segments2 = sleep_sleep_epi
        sleep_segments = np.vstack((sleep_segments1, sleep_segments2))
        sleep_segments = np.array(sorted(sleep_segments, key=lambda x: x[0]))

        # The function out. See above for its description.
        p_sleep_segments = []

        # Check whether there are any overlaps among the sleep episodes in 'sleep_segments'.
        if len(sleep_segments) > 1:
            seg1 = sleep_segments[0, :]
            seg2 = sleep_segments[1, :]

            # The function 'intervals_overlap' checks the presence of overlap between two inputs intervals.
            # See below for detailed descirption of the function.
            is_overlap = intervals_overlap(seg1, seg2, M)

            if not is_overlap:
                p_sleep_segments.append(seg1)
                p_sleep_segments.append(seg2)
            else:
                p_sleep_segments.append(np.array([seg1[0], seg2[1]]))

            for i in range(2, len(sleep_segments)):
                seg1 = p_sleep_segments[-1]
                seg2 = sleep_segments[i]
                is_overlap = intervals_overlap(seg1, seg2, M)
                if not is_overlap:
                    p_sleep_segments.append(seg2)
                else:
                    p_sleep_segments[-1] = np.array([seg1[0], seg2[1]])

            p_sleep_segments = np.array(p_sleep_segments)

        else:
            p_sleep_segments = sleep_segments

    else:
        if len(steps_sleep_epi) > 0:
            sleep_segments = steps_sleep_epi
        elif len(sleep_sleep_epi) > 0:
            sleep_segments = sleep_sleep_epi
        else:
            sleep_segments = np.array([])

        if len(sleep_segments) > 1:
            sleep_segments = np.array(sorted(sleep_segments, key=lambda x: x[0]))

            p_sleep_segments = []

            seg1 = sleep_segments[0, :]
            seg2 = sleep_segments[1, :]
            is_overlap = intervals_overlap(seg1, seg2, M)

            if not is_overlap:
                p_sleep_segments.append(seg1)
                p_sleep_segments.append(seg2)
            else:
                p_sleep_segments.append(np.array([seg1[0], seg2[1]]))

            for i in range(2, len(sleep_segments)):
                seg1 = p_sleep_segments[-1]
                seg2 = sleep_segments[i]
                is_overlap = intervals_overlap(seg1, seg2, M)
                if not is_overlap:
                    p_sleep_segments.append(seg2)
                else:
                    p_sleep_segments[-1] = np.array([seg1[0], seg2[1]])

            p_sleep_segments = np.array(p_sleep_segments)
        else:
            p_sleep_segments = sleep_segments

    return p_sleep_segments


def intervals_overlap(interval1, interval2, M):
    """This function checks whether there is overlap between input intervals, interval 1 and interval 2.

    Inputs
    ▪ interval 1 & interval 2: Two intervals that will be checked for overlap.
    ▪ M: This parameter determines whether to merge interval 1 and interval 2 (i.e., two input sleep episodes of this function). If the time gap between interval 1 and interval 2 is less than M minutes, they are merged. For instance, with M set to 600 seconds (i.e., 10 minutes) and interval 1 = [a1, b1] and interval 2 = [a2, b2], where b1 < a2, if (a2 - b1) is less than 10 minutes, the two intervals are combined into [a1, b2].

    Outputs
    ▪ True or False: If the output is True, it indicates that the input intervals overlap. If the output is False, it means that the two input intervals do not overlap.

    Expected inputs and outputs
    ▪ interval 1: 1x2 array, each element represnts Unix time. (e.g., np.array([1705539693, 1705568493])).
    ▪ interval 2: 1x2 array, each element represents Unix time. (e.g., np.array([1705539693, 1705568493])).
    ▪ True or False: if there are overlaps, True. Otherwise, False.

    Information about type inputs and outputs
    ▪ interval 1: numpy array. The type of each element is integer (int32).
    ▪ interval 2: numpy array. The type of each element is integer (int32).
    ▪ True or False: bool
    """
    # Sort the two intervals based on the value in the first column.
    intervals = np.vstack((interval1, interval2))
    intervals = np.array(sorted(intervals, key=lambda x: x[0]))

    # Extract start and end times from the sorted intervals.
    start1, end1 = intervals[0, :]
    start2, end2 = intervals[1, :]

    # Check the presence of overlaps between the two intervals.
    if start2 - end1 < M:
        return True
    else:
        return False


def extract_sleep_paras(p_sleep_segments):
    """This function extracts sleep parameters of the main sleep: sleep onset time, sleep offset time, midpoint of sleep, length of the main sleep.
    It also groups sleep episodes and their duration based on the sleep offset date.

    Inputs
    ▪ p_sleep_segments: A collection of sleep episodes. It follows the same format as the ‘step_sleep_epi’ input of the function ‘check_and_merge_sleep_episodes’.
                                In the sleep analysis, the output of the function ‘check_and_merge_sleep_episodes’ serves as the input.

    Outputs
    ▪ sleep_seg_grouping: A list organizing sleep episodes based on their sleep offset date.
                                  When sleep episodes share the same sleep offset date, they are placed into a common group.
                                  For example, if the list has N1 elements, this represents that there are N1 different groups.
                                  Each element in the list is N2x2 array, following the format of the ‘step_sleep_epi’ input. Note that N2 can vary among different elements in the list.
    ▪ sleep_len_grouping: A list organizing the duration of sleep episodes based on their sleep offset date, following a similar structure to 'sleep_seg_grouping.'
                                  However, each element in the list is a N2x1 array, where each component of the array represents the sleep duration.
    ▪ onset_date_set: An array containing sleep onset dates for the main sleep
    ▪ offset_date_set: An array containing sleep offset dates for the main sleep
    ▪ midpoint_date_set: An array containing the dates of the sleep midpoints for the main sleep.
    ▪ onset_time_set: An array containing sleep onset time (HH:MM:SS) for the main sleep
    ▪ offset_time_set: An array containing sleep offset time (HH:MM:SS) for the main sleep
    ▪ midpoint_time_set: An array containing the midpoint of the sleep (HH:MM:SS) for the main sleep
    ▪ sleep_length_set: An array containing the durations of the main sleeps.

    Expected inputs and outputs
    ▪ p_sleep_segments: Nx2 array, each element represnts Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))
    ▪ sleep_seg_grouping: Nx1 list, each element in the list is Mx2 array, following the format of the ‘step_sleep_epi’ input. Note that M can vary among different elements in the list.
    ▪ sleep_len_grouping: Nx1 list, each element in the list is Mx1 array where each componenent of the array represents the sleep duration.
    ▪ onset_date_set: Nx1 array
    ▪ offset_date_set: Nx1 array
    ▪ midpoint_date_set: Nx1 array
    ▪ onset_time_set: Nx1 array
    ▪ offset_time_set: Nx1 array
    ▪ midpoint_time_set: Nx1 array
    ▪ sleep_length_set: Nx1 array
    Note that N denotes an aritary interger to specific the format of the inputs and outputs. Thus, the value of N can vary acroos inputs and ouputs.

    Information about type inputs and outputs
    ▪ p_sleep_segments: numpy array. The type of each element is integer (int32).
    ▪ sleep_seg_grouping: numpy array. The type of each element is integer (int32).
    ▪ sleep_len_grouping: numpy array. The type of each element is integer (int32).
    ▪ onset_date_set: string (<class 'str'>).
    ▪ offset_date_set: string (<class 'str'>).
    ▪ midpoint_date_set: string (<class 'str'>).
    ▪ onset_time_set: numpy array. The type of each element is integer (int32).
    ▪ offset_time_set: numpy array. The type of each element is integer (int32).
    ▪ midpoint_time_set: numpy array. The type of each element is float.
    ▪ sleep_length_set: numpy array. The type of each element is integer (int32).

    Remarks
    ▪ Sleep episodes were grouped based on their sleep offset date.
    ▪ The main sleep is defined as the sleep episode with the longest duration among sleep episodes in the same group. If there are more than two sleep episodes with the longest duration, the one with the earliest sleep onset time is selected as the main sleep among them.
    """
    # starts and ends are arrays including sleep onset and offset times.
    # Note that sleep onset and offset times are represented as Unix time, as described above, following the matlab codes used in Bowman et al., 2021
    starts = p_sleep_segments[:, 0]
    ends = p_sleep_segments[:, 1]

    # sleep_length is an array including sleep durations
    sleep_length = ends - starts

    # Group sleep episodes and sleep durations based on sleep offset date.
    ends_date = []
    for k in range(len(ends)):
        seconds_in_a_day = 60 * 60 * 24
        ends_date.append(np.floor(ends[k] / seconds_in_a_day))
    ends_date = np.array(ends_date)

    unique_date = np.unique(ends_date)
    sleep_seg_grouping = [p_sleep_segments[ends_date == date] for date in unique_date]
    sleep_len_grouping = [sleep_length[ends_date == date] for date in unique_date]

    # The empty outputs. Appropriate elements will be added. See below
    onset_date_set = []
    offset_date_set = []
    midpoint_date_set = []
    onset_time_set = []
    offset_time_set = []
    midpoint_time_set = []
    sleep_length_set = []

    # Comput sleep onset, offset, and midpoint dates, their times, and the druation of the main sleep.
    # The computed parameters are added in the outputs.
    for i in range(len(sleep_seg_grouping)):
        seg_group_set = sleep_seg_grouping[i]
        len_group_set = sleep_len_grouping[i]

        max_posi = np.where(len_group_set == np.max(len_group_set))[0]
        main_sleep_length = np.max(len_group_set)

        seconds_in_an_hour = 60 * 60
        sleep_length_set.append(main_sleep_length / seconds_in_an_hour)

        # The case where the number of sleep episodes with the longest duration among all the sleep episdies is one.
        if len(max_posi) == 1:
            main_sleep = seg_group_set[max_posi]
            onset = int(main_sleep[0][0])
            offset = int(main_sleep[0][1])
            midpoint = (onset + offset) / 2

            # onset_object = datetime.utcfromtimestamp(onset)
            # offset_object = datetime.utcfromtimestamp(offset)
            # midpoint_object = datetime.utcfromtimestamp(midpoint)
            onset_object = datetime.fromtimestamp(onset, timezone.utc)
            offset_object = datetime.fromtimestamp(offset, timezone.utc)
            midpoint_object = datetime.fromtimestamp(midpoint, timezone.utc)

            sleep_onset_date = onset_object.strftime("%Y-%m-%d %H:%M:%S local timezone")
            sleep_offset_date = offset_object.strftime(
                "%Y-%m-%d %H:%M:%S local timezone"
            )
            sleep_midpoint_date = midpoint_object.strftime(
                "%Y-%m-%d %H:%M:%S local timezone"
            )

            seconds_in_a_day = 60 * 60 * 24
            hours_in_a_day = 24
            sleep_onset_time = round(
                ((onset / seconds_in_a_day) - np.floor(onset / seconds_in_a_day))
                * hours_in_a_day,
                5,
            )
            sleep_offset_time = round(
                ((offset / seconds_in_a_day) - np.floor(offset / seconds_in_a_day))
                * hours_in_a_day,
                5,
            )
            sleep_midpoint_time = round(
                ((midpoint / seconds_in_a_day) - np.floor(midpoint / seconds_in_a_day))
                * hours_in_a_day,
                5,
            )

            onset_date_set.append(sleep_onset_date)
            offset_date_set.append(sleep_offset_date)
            midpoint_date_set.append(sleep_midpoint_date)
            onset_time_set.append(sleep_onset_time)
            offset_time_set.append(sleep_offset_time)
            midpoint_time_set.append(sleep_midpoint_time)

        # The case where the number of sleep episodes with the longest duration among all the sleep episdoes is more than one.
        else:
            main_sleeps = seg_group_set[max_posi]
            onsets = main_sleeps[:, 0]
            offsets = main_sleeps[:, 1]

            min_onset_posi = np.where(onsets == np.min(onsets))[0]

            onset = int(onsets[min_onset_posi][0])
            offset = int(offsets[min_onset_posi][0])
            midpoint = (onset + offset) / 2

            # onset_object = datetime.utcfromtimestamp(onset)
            # offset_object = datetime.utcfromtimestamp(offset)
            # midpoint_object = datetime.utcfromtimestamp(midpoint)
            onset_object = datetime.fromtimestamp(onset, timezone.utc)
            offset_object = datetime.fromtimestamp(offset, timezone.utc)
            midpoint_object = datetime.fromtimestamp(midpoint, timezone.utc)

            sleep_onset_date = onset_object.strftime("%Y-%m-%d %H:%M:%S local timezone")
            sleep_offset_date = offset_object.strftime(
                "%Y-%m-%d %H:%M:%S local timezone"
            )
            sleep_midpoint_date = midpoint_object.strftime(
                "%Y-%m-%d %H:%M:%S local timezone"
            )

            seconds_in_a_day = 60 * 60 * 24
            hours_in_a_day = 24
            sleep_onset_time = round(
                ((onset / seconds_in_a_day) - np.floor(onset / seconds_in_a_day))
                * hours_in_a_day,
                5,
            )
            sleep_offset_time = round(
                ((offset / seconds_in_a_day) - np.floor(offset / seconds_in_a_day))
                * hours_in_a_day,
                5,
            )
            sleep_midpoint_time = round(
                ((midpoint / seconds_in_a_day) - np.floor(midpoint / seconds_in_a_day))
                * hours_in_a_day,
                5,
            )

            onset_date_set.append(sleep_onset_date)
            offset_date_set.append(sleep_offset_date)
            midpoint_date_set.append(sleep_midpoint_date)
            onset_time_set.append(sleep_onset_time)
            offset_time_set.append(sleep_offset_time)
            midpoint_time_set.append(sleep_midpoint_time)

    # Convert the output type from a list to an array.
    onset_date_set = np.array(onset_date_set)
    offset_date_set = np.array(offset_date_set)
    midpoint_date_set = np.array(midpoint_date_set)
    onset_time_set = np.array(onset_time_set)
    offset_time_set = np.array(offset_time_set)
    midpoint_time_set = np.array(midpoint_time_set)
    sleep_length_set = np.array(sleep_length_set)

    return (
        sleep_seg_grouping,
        sleep_len_grouping,
        onset_date_set,
        offset_date_set,
        midpoint_date_set,
        onset_time_set,
        offset_time_set,
        midpoint_time_set,
        sleep_length_set,
    )


def exclude_nonzero_segs(zero_step_count_segs, nonzero_step_count_segs):
    """This function check for overlap between intervals with zero step count and intervals with nonzero step count. If any overlaps exist, the function eliminates the overlapping subintervals from intervals with zero step count.
    This function is needed to consider scenarios where step count data are collected using multiple devices (e.g., iPhone and Apple Watch).

    Inputs
    ▪ zero_step_count_segs: Intervals with zero step count are denoted as an Nx2 array. In this array, each row represents an interval, where the first element is the start point, and the second element is the end point.
    ▪ nonzero_step_count_segs: Intervals with nonzero step count, following the same format as the ‘zero_step_count_segs’ input.

    Outputs
    ▪ p_zero_step_count_segs: Intervals with zero step count that remain after excluding the overlapping intervals.

    Expected inputs and outputs
    ▪ zero_step_count_segs: Nx2 array, each element represnts Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))
    ▪ nonzero_step_count_segs: Nx2 array, each element represnts Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))
    ▪ p_zero_step_count_segs: Nx2 array, each element represnts Unix time. (e.g., np.array([[1705539693, 1705568493],[1705626093, 1705654893]]))

    Information about type inputs and outputs
    ▪ zero_step_count_segs: numpy array. The type of each element is integer (int32).
    ▪ nonzero_step_count_segs: numpy array. The type of each element is integer (int32).
    ▪ p_zero_step_count_segs: numpy array. The type of each element is integer (int32).
    """
    # Sort 'zero_step_count_segs' and 'nonzero_step_count_segs' based on the value in the first column
    zero_step_count_segs = np.array(sorted(zero_step_count_segs, key=lambda x: x[0]))
    nonzero_step_count_segs = np.array(
        sorted(nonzero_step_count_segs, key=lambda x: x[0])
    )

    # Check the presence of overlaps, and if they exist, merge them using the function ''check_and_merge_sleep_episodes'
    zero_step_count_segs = check_and_merge_sleep_episodes(
        zero_step_count_segs, np.array([]), 0
    )
    nonzero_step_count_segs = check_and_merge_sleep_episodes(
        nonzero_step_count_segs, np.array([]), 0
    )

    # The empty output. Appropriate elements will be added. See below.
    p_zero_step_count_segs = []

    for i in range(len(zero_step_count_segs)):
        zero_seg = zero_step_count_segs[i]
        overlap_indice = []

        # Check whether ith row (i.e., interval) in zero_step_count_segs ('zero_step_count_segs[i]') overlaps with internvals in 'nonzero_step_count_segs'
        for j in range(len(nonzero_step_count_segs)):
            nonzero_seg = nonzero_step_count_segs[j]

            if zero_seg[0] <= nonzero_seg[1] and nonzero_seg[0] <= zero_seg[1]:
                overlap_indice.append(True)
            else:
                overlap_indice.append(False)

        overlap_indice = np.array(overlap_indice)
        nonzero_segs = nonzero_step_count_segs[overlap_indice]

        # If there are no overlaps (i.e., nonzero_segs is empty), zero_seg ('zero_step_count_segs[i]') is appended to 'p_zero_step_count_segs' .
        if len(nonzero_segs) == 0:
            p_zero_step_count_segs.append(zero_seg)
        # If there are overlaps, the following is executed.
        else:
            for k in range(len(nonzero_segs)):
                if k == 0:
                    zero_seg_start = zero_seg[0]
                    zero_seg_end = zero_seg[1]
                    nonzero_seg_start = nonzero_segs[k][0]
                    nonzero_seg_end = nonzero_segs[k][1]

                    p_zero_seg = divide_seg(
                        np.array([zero_seg_start, zero_seg_end]),
                        np.array([nonzero_seg_start, nonzero_seg_end]),
                    )

                    num_interval_with_zero_step_count_after_exclusion = 2
                    if (
                        np.size(p_zero_seg)
                        == num_interval_with_zero_step_count_after_exclusion
                    ):
                        p_zero_step_count_segs.append(p_zero_seg)
                    elif (
                        np.size(p_zero_seg)
                        > num_interval_with_zero_step_count_after_exclusion
                    ):
                        p_zero_step_count_segs.append(p_zero_seg[0, :])
                        p_zero_step_count_segs.append(p_zero_seg[1, :])
                else:
                    zero_seg_start = p_zero_step_count_segs[-1][0]
                    zero_seg_end = p_zero_step_count_segs[-1][1]
                    nonzero_seg_start = nonzero_segs[k][0]
                    nonzero_seg_end = nonzero_segs[k][1]

                    p_zero_seg = divide_seg(
                        np.array([zero_seg_start, zero_seg_end]),
                        np.array([nonzero_seg_start, nonzero_seg_end]),
                    )

                    num_interval_with_zero_step_count_after_exclusion = 2
                    if (
                        np.size(p_zero_seg)
                        == num_interval_with_zero_step_count_after_exclusion
                    ):
                        p_zero_step_count_segs.append(p_zero_seg)
                    elif (
                        np.size(p_zero_seg)
                        > num_interval_with_zero_step_count_after_exclusion
                    ):
                        p_zero_step_count_segs.append(p_zero_seg[0, :])
                        p_zero_step_count_segs.append(p_zero_seg[1, :])

    p_zero_step_count_segs = np.array(p_zero_step_count_segs)
    p_zero_step_count_segs = check_and_merge_sleep_episodes(
        p_zero_step_count_segs, np.array([]), 0
    )

    return p_zero_step_count_segs


def divide_seg(seg1, seg2):
    """This function checks for overlap between internal 1 and interval 2, denoted as seg1 and seg2 in the function input, respectively.
    If interval 1 overlaps with interval 2, the function outputs the non-overlapping subinterval of interval 1.
    For example, Consider seg1 = [a1, b1], seg2 = [a2, b2], a1<a2, and a2<b1<b2. Then, the function output is [a1, a2].
    This function is used to create the function ‘exclude_nonzero_segs’ described above.

    Inputs
    ▪ seg1: Interval 1. It is a 1x2 array.
    ▪ seg2: Interval 2. It is a 1x2 array.

    Outputs
    ▪ The subinterval of interval 1 (seg1) non-overlapping with interval 2 (seg2).

    Expected outputs and inputs
    ▪ seg1: 1x2 array (e.g., np.array([1705539693, 1705568493])).
    ▪ seg2: 1x2 array (e.g., np.array([1705568483, 1705568503])).
    ▪ output: 1x2 array (e.g., np.array([1705539693, 1705568483])).

    Information about type inputs and outputs
    ▪ seg1: numpy array. The type of each element is integer (int32).
    ▪ seg2: numpy array. The type of each element is integer (int32).
    ▪ output: numpy array. The type of each element is integer (int32).
    """
    start1, end1 = seg1
    start2, end2 = seg2

    if start2 <= start1 < end2 < end1:
        return np.array([end2, end1])
    elif start1 < start2 and end2 < end1:
        return np.array([[start1, start2], [end2, end1]])
    elif start1 < start2 < end1 <= end2:
        return np.array([start1, start2])
    elif start2 <= start1 and end1 <= end2:
        return np.array([])
    else:
        return seg1


def sleep_parameters(step_count, sleep):
    """This function integrates all the function mentioned above. Specifically, it preprocesses wearable step and sleep data using function, such as ‘check_and_merge_sleep_episodes’ and ‘exclude_nonzero_segs’.
    Then, it extracts the sleep parameters using ‘extract_sleep_paras’ and organizes the parameters as a pandas DataFrame.

    Inputs
    ▪ step count: Wearable step data.
    ▪ sleep: Wearable sleep data.

    Outputs
    ▪ sleep_seg_grouping: A list organizing sleep episodes based on their sleep offset date. It follows the format of the ‘extract_sleep_paras’ output.
    ▪ sleep_len_grouping: A list organizing the duration of sleep episodes based on their sleep offset date. It follows the format of the ‘extract_sleep_paras’ output.
    ▪ sleep_df: A pandas DataFrame that provides a description of the sleep parameters.

    Expected inputs and outputs
    ▪ step count: See the example step data imported in 'Sleep_main_v3.ipynb'.
    ▪ sleep: See the example sleep data imported in 'Sleep_main_v3.ipynb'.
    ▪ sleep_seg_grouping: Nx1 list, each element in the list is Mx2 array, following the format of the ‘step_sleep_epi’ input. Note that M can vary among different elements in the list.
    ▪ sleep_len_grouping: Nx1 list, each element in the list is Mx1 array where each component of the array represents the sleep duration.
    ▪ sleep_df: The DataFrame consisting of 7 columns. The columns represent 'Main Sleep Onset Date', 'Main Sleep Offset Date', 'Sleep Midpoint Date', 'Main Sleep Onset Time', 'Main Sleep Offset Time', 'Sleep Midpoint Time', and 'Main Sleep Length'.

    Information about input and output type
    ▪ step count: pandas.core.frame.DataFrame. See the example step data imported in 'Sleep_main_v3.ipynb' for details of the type of each element.
    ▪ sleep: pandas.core.frame.DataFrame. See the example sleep data imported in 'Sleep_main_v3.ipynb' for details of the type of each element.
    ▪ sleep_seg_grouping: numpy array. The type of each element is integer (int32).
    ▪ sleep_len_grouping: numpy array. The type of each element is integer (int32).
    ▪ sleep_df: pandas.core.frame.DataFrame. The type of elements in the first, second, and third columns is str, and that in the remaining columns is float.
    """

    """"""
    # Extract essential information (e.g., step count and device information) from the step data and preprocess it accordingly.
    step_value = step_count["Value"]
    step_start_date = step_count["start_date"]
    step_end_date = step_count["end_date"]
    # step_time_zone = step_count['time_zone']
    step_device_type = []
    # step_device_type = step_count["device_name"]

    # M = 15 * 60  # 15 minutes
    M = 30 * 60  # 30 minutes
    step_value = np.array(step_value)

    step_time_stamps1 = []
    step_time_stamps2 = []
    step_time_offset_set = []
    step_device = []

    for date in step_start_date:
        timestamp_seconds = int(date.timestamp())
        step_time_stamps1.append(timestamp_seconds)

    for date in step_end_date:
        timestamp_seconds = int(date.timestamp())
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
    # device_names = np.array(["applewatch"]) # Assume all data was collected from Apple Watch for now.

    # The upcoming part is dedicated to extracting internvals with zero step counts.
    # We more trust the data collected using an Apple Watch

    # If there is data collected using the Apple Watch, execute the following procedure to extract the sleep episodes.
    if len(np.where(device_names == "applewatch")[0]) == 1:
        apple_watch_indice = np.where(step_device == "applewatch")[0]
        apple_watch_data = np.column_stack(
            (
                step_time_stamps1[apple_watch_indice],
                step_time_stamps2[apple_watch_indice],
                step_value[apple_watch_indice],
            )
        )
        apple_watch_data = np.array(sorted(apple_watch_data, key=lambda x: x[0]))

        other_indice = np.where(step_device != "applewatch")[0]
        other_data = np.column_stack(
            (
                step_time_stamps1[other_indice],
                step_time_stamps2[other_indice],
                step_value[other_indice],
            )
        )
        other_data = np.array(sorted(other_data, key=lambda x: x[0]))

        # If there is also data collected using devices other than the Apple Watch, execute the following procedure to extract the sleep episodes.
        if len(other_data) > 0:
            aw_zero_indices = apple_watch_data[:, 2] == 0
            other_zero_indices = other_data[:, 2] == 0
            aw_nonzero_indices = apple_watch_data[:, 2] > 0
            other_nonzero_indices = other_data[:, 2] > 0

            aw_zero_step_count_segs = apple_watch_data[aw_zero_indices]
            other_zero_step_count_segs = other_data[other_zero_indices]
            aw_nonzero_step_count_segs = apple_watch_data[aw_nonzero_indices]
            other_nonzero_step_count_segs = other_data[other_nonzero_indices]

            aw_zero_step_count_segs = aw_zero_step_count_segs[:, 0:2]
            other_zero_step_count_segs = other_zero_step_count_segs[:, 0:2]
            aw_nonzero_step_count_segs = aw_nonzero_step_count_segs[:, 0:2]
            other_nonzero_step_count_segs = other_nonzero_step_count_segs[:, 0:2]

            aw_zero_step_count_segs = np.array(
                sorted(aw_zero_step_count_segs, key=lambda x: x[0])
            )
            other_zero_step_count_segs = np.array(
                sorted(other_zero_step_count_segs, key=lambda x: x[0])
            )
            aw_nonzero_step_count_segs = np.array(
                sorted(aw_nonzero_step_count_segs, key=lambda x: x[0])
            )
            other_nonzero_step_count_segs = np.array(
                sorted(other_nonzero_step_count_segs, key=lambda x: x[0])
            )

            if (
                len(other_zero_step_count_segs) > 0
                and len(aw_nonzero_step_count_segs) > 0
            ):
                other_zero_step_count_segs = exclude_nonzero_segs(
                    other_zero_step_count_segs, aw_nonzero_step_count_segs
                )

            if (
                len(other_zero_step_count_segs) > 0
                and len(other_nonzero_step_count_segs) > 0
            ):
                other_zero_step_count_segs = exclude_nonzero_segs(
                    other_zero_step_count_segs, other_nonzero_step_count_segs
                )

            # M = 15 * 60  # 15 minutes
            # M = 30 * 60  # 30 minutes

            zero_step_count_segs = check_and_merge_sleep_episodes(
                aw_zero_step_count_segs, other_zero_step_count_segs, M
            )

        # If all data is collected using the Apple Watch, execute the following procedure.
        else:
            aw_zero_indices = apple_watch_data[:, 2] == 0
            aw_nonzero_indices = apple_watch_data[:, 2] > 0

            aw_zero_step_count_segs = apple_watch_data[aw_zero_indices]
            aw_nonzero_step_count_segs = apple_watch_data[aw_nonzero_indices]

            aw_zero_step_count_segs = aw_zero_step_count_segs[:, 0:2]
            aw_nonzero_step_count_segs = aw_nonzero_step_count_segs[:, 0:2]

            aw_zero_step_count_segs = np.array(
                sorted(aw_zero_step_count_segs, key=lambda x: x[0])
            )
            aw_nonzero_step_count_segs = np.array(
                sorted(aw_nonzero_step_count_segs, key=lambda x: x[0])
            )

            # M = 15 * 60  # 15 minutes
            zero_step_count_segs = check_and_merge_sleep_episodes(
                aw_zero_step_count_segs, np.array([]), M
            )

    # If all data is collected using devices other than the Apple Watch, execute the following procedure.
    else:
        """
        other_data = np.column_stack((step_time_stamps1, step_time_stamps2, step_value))
        other_data = np.array(sorted(other_data, key=lambda x: x[0]))

        other_zero_indices = other_data[:, 2] == 0
        other_nonzero_indices = other_data[:, 2] > 0

        other_zero_step_count_segs = other_data[other_zero_indices]
        other_nonzero_step_count_segs = other_data[other_nonzero_indices]

        other_zero_step_count_segs = other_zero_step_count_segs[:, 0:2]
        other_nonzero_step_count_segs = other_nonzero_step_count_segs[:, 0:2]

        other_zero_step_count_segs = np.array(
            sorted(other_zero_step_count_segs, key=lambda x: x[0])
        )
        other_nonzero_step_count_segs = np.array(
            sorted(other_nonzero_step_count_segs, key=lambda x: x[0])
        )

        if (
            len(other_zero_step_count_segs) > 0
            and len(other_nonzero_step_count_segs) > 0
        ):
            other_zero_step_count_segs = exclude_nonzero_segs(
                other_zero_step_count_segs, other_nonzero_step_count_segs
            )

        zero_step_count_segs = check_and_merge_sleep_episodes(
            other_zero_step_count_segs, np.array([]), M
        )
        """

    # Extract essential information (e.g., sleep state) from the step data and preprocess it accordingly.
    sleep_value = sleep["Value"]
    sleep_start_date = sleep["start_date"]
    sleep_end_date = sleep["end_date"]
    # sleep_time_zone = sleep['time_zone']

    sleep_value = np.array(sleep_value)

    sleep_time_stamps1 = []
    sleep_time_stamps2 = []
    sleep_time_offset_set = []

    for date in sleep_start_date:
        timestamp_seconds = int(date.timestamp())
        sleep_time_stamps1.append(timestamp_seconds)

    for date in sleep_end_date:
        timestamp_seconds = int(date.timestamp())
        sleep_time_stamps2.append(timestamp_seconds)

    # for time_string in sleep_time_zone:
    #     time_offset = timedelta(
    #         hours=int(time_string[:3]), minutes=int(time_string[4:])
    #     )
    #     time_offset_seconds = int(time_offset.total_seconds())
    #     sleep_time_offset_set.append(time_offset_seconds)

    sleep_time_stamps1 = np.array(sleep_time_stamps1)
    sleep_time_stamps2 = np.array(sleep_time_stamps2)
    sleep_time_offset_set = np.array(sleep_time_offset_set)

    # Store the interval start time, interval end time, and sleep value in the sleep_data as an array in the form of Nx3.
    # sleep_data = []
    sleep_data = sleep.copy()

    """
    for i in range(len(sleep_time_stamps1)):
        sleep_data.append(
            [sleep_time_stamps1[i], sleep_time_stamps2[i], sleep_value[i]]
        )
    sleep_data = np.array(sorted(sleep_data, key=lambda x: x[0]))

    # Classify states based on the sleep values collected from wearables.    
    inbed = sleep_data[np.where(sleep_data[:, 2] == 0)]
    asleep = sleep_data[np.where(sleep_data[:, 2] == 1)]
    awake = sleep_data[np.where(sleep_data[:, 2] == 2)]
    intersleep = sleep_data[np.where(sleep_data[:, 2] == 3)]
    deep = sleep_data[np.where(sleep_data[:, 2] == 4)]
    rem = sleep_data[np.where(sleep_data[:, 2] == 5)]
    """

    sleep_data["start_date"] = sleep_time_stamps1
    sleep_data["end_date"] = sleep_time_stamps2
    inbed = sleep_data[sleep_data["Value"] == "restless"].to_numpy()
    asleep = sleep_data[sleep_data["Value"] == "asleep"].to_numpy()
    awake = sleep_data[(sleep_data["Value"] == "awake") | (sleep_data["Value"] == "wake")].to_numpy()
    intersleep = sleep_data[sleep_data["Value"] == "light"].to_numpy()
    deep = sleep_data[sleep_data["Value"] == "deep"].to_numpy()
    rem = sleep_data[sleep_data["Value"] == "rem"].to_numpy()
    
    # Define sleep and awake
    awake_segs = awake
    awake_segs = awake_segs[:, 0:2]
    sleep_segs = np.vstack((inbed, asleep, intersleep, deep, rem))
    """ sleep_segs = np.vstack(
                        (asleep, intersleep, deep, rem)
                        )  """
    # Here, we did not consider inbed as sleep state. Feel free to revise this assumption.
    sleep_segs = np.array(sorted(sleep_segs, key=lambda x: x[0]))
    # sleep_segs = sleep_segs[:, 0:2]

    # Check if there are overlaps betwen sleep episodes and awake episodes.
    # If overlaps exist, exclude the overlappoing subintervals from sleep episodes.
    if len(sleep_segs) > 0 and len(awake_segs) > 0:
        sleep_segs = sleep_segs[:, 0:2]
        sleep_segs = exclude_nonzero_segs(sleep_segs, awake_segs)

    sleep_segs = check_and_merge_sleep_episodes(sleep_segs, np.array([]), M)

    # Check if there are overlaps between intervals with zero step counts and sleep episodes.
    # If overlaps exist, merge the overlapping intervals and store them in an array 'sleep_segs' below.
    # Note that non-overlapping intervals with zero step counts are excluded in the array 'sleep_segs'.

    """
    if len(zero_step_count_segs) > 0:
        sleep_segs_store = sleep_segs

        # M = 10 * 60  # 10 minutes
        # M = 20 * 60  # 20 minutes

        sleep_segs = check_and_merge_sleep_episodes(sleep_segs, zero_step_count_segs, M)
        sleep_segs = np.array(
            [seg for seg in sleep_segs if seg not in zero_step_count_segs]
        )

        if len(sleep_segs) == 0:
            sleep_segs = sleep_segs_store
        else:
            diff_sleep_segs = np.array(
                [seg for seg in sleep_segs_store if seg not in sleep_segs]
            )

            if len(diff_sleep_segs) > 0:
                sleep_segs = np.vstack((sleep_segs, diff_sleep_segs))
                sleep_segs = np.array(sorted(sleep_segs, key=lambda x: x[0]))

        # A collection of durations for intervals with zero step count.
        zero_step_int_length = zero_step_count_segs[:, 1] - zero_step_count_segs[:, 0]

        # Consider the intervals with zero step count lasting longer than 2 hours (120 minutes) as sleep episodes, following Bowman et al., Cell Rep. Methods 2021.
        seconds_in_two_hours = 120 * 60
        sleep_segs_from_step_count = zero_step_count_segs[
            np.where(zero_step_int_length > seconds_in_two_hours)
        ]

        # Check the presence of overlaps between sleep episodes obtained from sleep data ('sleep_segs') and sleep episodes obtained from step data ('sleep_segs_from_step_count').
        sleep_segs = check_and_merge_sleep_episodes(
            sleep_segs, sleep_segs_from_step_count, M
        )
    """

    # Estimate sleep parameters using the function ' extract_sleep_paras'
    (
        sleep_seg_grouping,
        sleep_len_grouping,
        onset_date_set,
        offset_date_set,
        midpoint_date_set,
        onset_time_set,
        offset_time_set,
        midpoint_time_set,
        sleep_length_set,
    ) = extract_sleep_paras(sleep_segs)

    # Make a pandas DataFrame including the estimated sleep parameters.
    sleep_paras_table = np.column_stack(
        (
            onset_date_set,
            offset_date_set,
            midpoint_date_set,
            onset_time_set,
            offset_time_set,
            midpoint_time_set,
            sleep_length_set,
        )
    )
    sleep_df = pd.DataFrame(
        sleep_paras_table,
        columns=[
            "main_sleep_onset_date",
            "main_sleep_offset_date",
            "sleep_midpoint_date",
            "main_sleep_onset_time",
            "main_sleep_offset_time",
            "sleep_midpoint_time",
            "main_sleep_length",
        ],
    )
    # sleep_df.to_pickle('sleep_paras.pickle')

    return sleep_seg_grouping, sleep_len_grouping, sleep_df


def circular_refine(data):
    """This function appropriately aligns time series of the circular variables before anomaly detecition.
    For example, consider a time series representing a 24-hour circular variable: [3, 2, 1, 23.7].
    Recognizing the circularity, the difference between 1 and 23.7 is 1.3.
    Hence, for anomaly detection, instead of using [3, 2, 1, 23.7], we should use [3, 2, 1, -0.3].
    The ‘circular_refine’ function is utilized before applying the ARIMA anomaly detection algorithm to make this adjustment.

    Inputs
    ▪ data: The input time series

    Outputs
    ▪ refine_data: The aligned time series.

    Expected inputs and outputs
    ▪ data: 1xN array (e.g., np.array([23.1, 22.5, 22.8, 23.2])).
    ▪ refine_ddata: 1xN array (e.g., np.array([23.1, 22.5, 22.8, 23.2])).

    Information about input and output type
    ▪ data: numpy array. The type of each element is float.
    ▪ refine_data: numpy array. The type of each elemenet is float.
    """
    refine_data = []
    for i in range(len(data)):
        if i == 0:
            refine_data.append(data[i])
        else:
            mean_value = np.mean(data[0:i])
            if data[i] - mean_value > 12:
                refine_data.append(data[i] - 24)
            elif data[i] - mean_value < -12:
                refine_data.append(data[i] + 24)
            else:
                refine_data.append(data[i])

    return np.array(refine_data)


def sleep_outputs(raw_step_data, raw_sleep_data):
    """This function is used to extract sleep parameters from raw step and sleep data.

    Inputs
    ▪ raw_step_data: raw step data.
    ▪ raw_sleep_data: raw sleep data.

    Outputs
    ▪ SLEEPoutputs: The dataframe containing the sleep parameters, such as sleep onset and offset time, the length of the main sleep.

    Information about input and output type
    ▪ raw_step_data: pandas.core.frame.DataFrame. See the example in 'Circadian_Rhythms_main_v1' for details.
    ▪ raw_sleep_data: pandas.core.frame.DataFrame. See the example in 'Circadian _Rhythms_main_v1' for details.
    ▪ SLEEPoutputs: pandas.core.frame.DataFrame. The type of elements in the first, second, and third columns is str, and that in the remaining columns is float.
    """
    # If there is no data available for either steps or sleep, please print the following message.
    if len(raw_step_data) == 0:
        print("There is no information available in the step data.")
        SLEEPoutputs = "There is no information available in the step data."
    if len(raw_sleep_data) == 0:
        print("There is no information available in the sleep data.")
        SLEEPoutputs = "There is no information available in the sleep data."

    if len(raw_step_data) == 0 and len(raw_sleep_data) == 0:
        SLEEPoutputs = "There is no information available in both the step data and the sleep data."

    # Conduct the analysis if there is data available for either steps, sleep, or both.
    #     if len(raw_step_data) > 0 or len(raw_sleep_data) > 0:

    # "len(raw_sleep_data) > 1" allows us to avoid the scenario in which we are using dummy sleep data
    if len(raw_step_data) > 0 or len(raw_sleep_data) > 1:
        # Extract sleep parameters using the function 'sleep_parameters'.
        sleep_seg_grouping, sleep_len_grouping, sleep_df = sleep_parameters(
            raw_step_data, raw_sleep_data
        )

        # Assign the extracted sleep parameters to individual arrays. sleep onset, sleep_offset, sleep_midpoint, and main_sleeplen.
        sleep_onset = sleep_df.iloc[:, 3].values.astype(float)
        sleep_offset = sleep_df.iloc[:, 4].values.astype(float)
        sleep_midpoint = sleep_df.iloc[:, 5].values.astype(float)
        main_sleeplen = sleep_df.iloc[:, 6].values.astype(float)

        # Because we focus on finding anomalies in the main sleep, we remove the non-main sleep episodes.
        # Specifically, if the duration of sleep episode <= 3 hours, 9:00pm <= sleep onset time , and 11:00pm <= sleep offset time <= 0:03am, the sleep episode is not considered as the main sleep.
        # Such sleep episodes are excluded in the analysis.
        # As the first step to execute this exclusion, we merge the arrays having the sleep parameters as follows:
        sleep_variables = np.column_stack(
            (sleep_onset, sleep_offset, sleep_midpoint, main_sleeplen)
        )

        # As the second step, we collect indices of the sleep episodes that must be excluded in the analysis.
        minimum_duration_for_main_sleep = 3
        onset_criterion_for_main_sleep_detect = 21
        offset_criterion_for_main_sleep_detect1 = 23
        offset_criterion_for_main_sleep_detect2 = 0.05
        exclude_indice = []
        for i in range(len(main_sleeplen)):
            if (
                main_sleeplen[i] <= minimum_duration_for_main_sleep
                and sleep_onset[i] >= onset_criterion_for_main_sleep_detect
                and (
                    (sleep_offset[i] >= offset_criterion_for_main_sleep_detect1)
                    or (sleep_offset[i] <= offset_criterion_for_main_sleep_detect2)
                )
            ):
                exclude_indice.append(i)

        # As the third step, using the indices, we exclude the sleep parameters of the non-main sleep episodes.
        sleep_variables = sleep_variables[
            ~np.isin(np.arange(sleep_variables.shape[0]), exclude_indice)
        ]
        sleep_df = sleep_df.drop(exclude_indice)
        SLEEPoutputs = sleep_df

        return SLEEPoutputs
