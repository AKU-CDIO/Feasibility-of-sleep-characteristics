"""Functions for extracting a circadian rhythm in heart rate and other physiological parameters from wearble heart rate and step data."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import circstd


def ALSM_nonlinear_version(hr_data, steps_data, bin_size):
    """This function is used to extract a circadian rhythm in heart rate and other physiological parameters from wearble heart rate and step data.
    See Bowman et al., Cell Rep. Methods 2021 and Kim et al., J R Soc Interface 2023 for details.

    Inputs
    ▪ hr_data: The heart rate data preproceed using the funtion 'heart_rate_data_preprocessing' described above. The heart rate data collected during the sleep state are excluded in the analysis. Note that this excusion is performed only when sleep data is available.
    ▪ steps_data: The step count data preproceed using the function 'step_data_preprocessing' described above.
    ▪ bin_size: The bin size represents the duration for grouping the wearable data. It is set to 5 minutes, following the previous work (Bowman et et al., Cell Rep. Methods 2021).

    Outputs
    ▪ dmy_hr: The date on which we applied the ALSM algorithm to analyze the heart rate data.
    ▪ ALSMoutputs: The pandas Dataframe recording the estiamted parameters.

     Information about input and output type
    ▪ hr_data: Nx2 numpy array. The type of each element is float.
    ▪ steps_data: Nx2 numpy array. The type of each element is float.
    ▪ bin_size: An integer (e.g., 5).
    ▪ dmy_hr: numpy array. The type of each element is float.
    ▪ ALSMoutputs:  pandas.core.frame.DataFrame.
    """
    # Global variables. They are described below when they are defined.
    global hr_avg, step_avg, N

    # The empty function output. The analysis results will be added to this output.
    ALSMoutputs = []

    # Assign the elements in heart rate and step data to the respective descriptive variables.
    # Note that the first column represents the measurement time, and the second column represents the measurement value.
    hr_dates = hr_data[:, 0]
    steps_dates = steps_data[:, 0]
    hr_vals = hr_data[:, 1]
    steps_vals = steps_data[:, 1]

    # Compute the number of days we will analyze.
    hr_days = np.unique(np.floor(hr_dates))
    dmy_hr = np.arange(hr_days[0], hr_days[-1] + 2)
    num_days = len(dmy_hr) - 2
    print("Num days = " + str(num_days))
    # Exclude the heart rate data collected during the period when the step count is consecutively zero.
    # This is performed using the function 'constant_steps_filter2' described below.
    minutes_in_two_hours = 120
    hr_dates, hr_vals = constant_steps_filter2(
        hr_dates, hr_vals, steps_dates, steps_vals, minutes_in_two_hours
    )

    # 'epara' describes the estimated parameters. None will be repaced with the estimated parameter values below.
    epara = None

    # Start the fitting for each day.
    for i in range(num_days):
        # The data collected during the analysis period over two days is extracted from the entire dataset.
        steps_times = steps_dates[
            (steps_dates >= dmy_hr[i]) & (steps_dates < dmy_hr[i + 2])
        ]
        steps_values = steps_vals[
            (steps_dates >= dmy_hr[i]) & (steps_dates < dmy_hr[i + 2])
        ]
        hr_times = hr_dates[(hr_dates < dmy_hr[i + 2]) & (hr_dates >= dmy_hr[i])]
        hr_values = hr_vals[(hr_dates < dmy_hr[i + 2]) & (hr_dates >= dmy_hr[i])]

        # Convert the unit of the time from days into minutes.
        minutes_in_a_day = 24 * 60
        hr_times = hr_times * minutes_in_a_day
        steps_times = steps_times * minutes_in_a_day
        step_count = np.sum(steps_values)

        # If there are no heart rate data in the anlaysis period, append NaN to the function output. Then, continue to analyze the data in the next analysis period.
        if len(hr_times) == 0:
            # num_points = len(hr_avg[:, 0])
            num_points = 0
            python_datetime = (
                datetime.fromordinal(int(dmy_hr[i + 1]))
                + timedelta(days=np.float64(dmy_hr[i + 1] % 1))
                - timedelta(days=366)
            )
            ALSMoutputs.append(
                [
                    python_datetime,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    num_points,
                    step_count,
                ]
            )
            continue
        # Otherwise, data binning is performed before the nonlinear curve fitting.
        else:
            raw_steps_data = np.column_stack((steps_times, steps_values))
            raw_hr_data = np.column_stack((hr_times, hr_values))

            # Find all unique binned times for heart rate data.
            hr_avg, _, idx = np.unique(
                np.floor(raw_hr_data[:, 0] / bin_size),
                return_index=True,
                return_inverse=True,
            )

            # Average Hr measurements in same bin.
            if len(idx) > 1:
                val = np.bincount(idx, weights=np.float64(raw_hr_data[:, 1])) / np.bincount(idx)
            elif len(idx) == 1: 
                val = np.float64(raw_hr_data[:, 1])


            # Combine unique times and averages.
            hr_avg = np.column_stack((hr_avg, val))

            try:
                # Find leftmost and rightmost bin.
                left_min = np.floor(
                    min(raw_hr_data[0, 0], raw_steps_data[0, 0]) / bin_size
                )
                right_max = np.floor(
                    max(raw_hr_data[-1, 0], raw_steps_data[-1, 0]) / bin_size
                )
            except:
                left_min = np.floor(raw_hr_data[0, 0] / bin_size)
                right_max = np.floor(raw_hr_data[-1, 0] / bin_size)

            # Total length of interval containing heart rate data.
            period_offset = np.array([left_min, right_max - left_min + 1]) * bin_size

            # The number of measurements after averaging same times.
            N = hr_avg.shape[0]

            # Fill in any gaps in step data with zeros.
            step_int = np.int32(raw_steps_data[:, 0])
            steps_new = np.zeros((int(period_offset[1]), 2))
            steps_new[:, 0] = period_offset[0] + np.arange(int(period_offset[1]))
            steps_new[step_int - int(period_offset[0]), 1] = raw_steps_data[:, 1]

            # Average step data into bins (including zeros).
            step_avg, _, idx = np.unique(
                np.floor(steps_new[:, 0] / bin_size),
                return_index=True,
                return_inverse=True,
            )
            val = np.bincount(idx, weights=steps_new[:, 1]) / np.bincount(idx)
            step_avg = np.column_stack((step_avg, val))

            # We only need to keep the step bins corresponding to heart rate data.
            int_array = [int(s) for s in hr_avg[:, 0] - step_avg[0, 0]]
            step_avg = step_avg[int_array, :]

            # If the number of measurements after averaging same times is smaller than 20, we do not estimate the parameters, and just return NaN.
            if len(hr_avg[:, 0]) < 20:
                num_points = len(hr_avg[:, 0])
                python_datetime = (
                    datetime.fromordinal(int(dmy_hr[i + 1]))
                    + timedelta(days=np.float64(dmy_hr[i + 1] % 1))
                    - timedelta(days=366)
                )
                ALSMoutputs.append(
                    [
                        python_datetime,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        num_points,
                        step_count,
                    ]
                )

                continue

            # Otherwise, proceed with the following.
            # The second data reprocessing step to use the ALSM in a suitable manner.
            # If a data point has no neighboring data points, it is excluded from the analysis. For instance, there are data points at time t,
            # but there are no data points at time t + binsize (i.e., 5 minutes). Then, the points at t are exlcuded from the analysis.
            # Note that this data preprocessing process is required to use the ALSM in a suitable manner.

            # arbit_constant: A constant only used for the preprocessing process.
            # Note that you can define the constant to be an arbitrary value, which is different to all the wearable measurement values.
            # We recommend using negative values as follows:
            arbit_constant = -1e3

            time_difference = np.diff(hr_avg[:, 0])
            data_num1 = len(time_difference)

            heart_rate1 = arbit_constant * np.ones(data_num1)
            heart_rate2 = arbit_constant * np.ones(data_num1)
            activity1 = arbit_constant * np.ones(data_num1)
            activity2 = arbit_constant * np.ones(data_num1)
            time1 = arbit_constant * np.ones(data_num1)
            time2 = arbit_constant * np.ones(data_num1)

            for ii in range(data_num1):
                if np.abs(time_difference[ii] - 1) < 0.01:
                    heart_rate1[ii] = hr_avg[ii, 1]
                    heart_rate2[ii] = hr_avg[ii + 1, 1]
                    activity1[ii] = step_avg[ii, 1]
                    activity2[ii] = step_avg[ii + 1, 1]
                    time1[ii] = hr_avg[ii, 0] * bin_size
                    time2[ii] = hr_avg[ii + 1, 0] * bin_size

            heart_rate1 = heart_rate1[heart_rate1 != arbit_constant]
            heart_rate2 = heart_rate2[heart_rate2 != arbit_constant]
            activity1 = activity1[activity1 != arbit_constant]
            activity2 = activity2[activity2 != arbit_constant]
            time1 = time1[time1 != arbit_constant]
            time2 = time2[time2 != arbit_constant]

            # If the number of data points after the exclusion described above is smaller than 20, we do not estimate the parameters, and just return NaN.
            data_num2 = len(heart_rate2)
            if data_num2 < 20:
                num_points = len(hr_avg[:, 0])
                python_datetime = (
                    datetime.fromordinal(int(dmy_hr[i + 1]))
                    + timedelta(days=np.float64(dmy_hr[i + 1] % 1))
                    - timedelta(days=366)
                )
                ALSMoutputs.append(
                    [
                        python_datetime,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        num_points,
                        step_count,
                    ]
                )
                continue

            # The nonlinear version of the approximation-based least squares method (see Kim et al., J R Soc Interface 2023).
            # We assuemd that the free-running period (tau) is 24 hours.
            tau = 24

            # We reformulate and approximate the mathematical model of the herat rate circadian rhythm (Bowman et al., 2021)
            # to convert the model with correlated noise to that with uncorrelated (i.e., Gaussian) noise. Then, we rewrite it in matrix notation.
            xmatrix = np.zeros((data_num2, 5))
            xmatrix[:, 0] = np.cos((2 * np.pi / tau) * np.mod((time2 / 60), 24))
            xmatrix[:, 1] = np.sin((2 * np.pi / tau) * np.mod((time2 / 60), 24))
            xmatrix[:, 2] = heart_rate1
            xmatrix[:, 3] = activity2
            xmatrix[:, 4] = -activity1

            # Create initial guess for regression using ALSM.
            if epara is None:
                # In the first loop, we define the initial guess to be values previously reported in Bowman et al., 2021.
                initial_guess = [
                    73,
                    4 * np.cos((5 / 4) * np.pi),
                    4 * np.sin((5 / 4) * np.pi),
                    0.9,
                    0.3,
                ]
                initial_guess = [
                    initial_guess[0] * (1 - initial_guess[3]),
                    initial_guess[1] * (1 - initial_guess[3]),
                    initial_guess[2] * (1 - initial_guess[3]),
                    initial_guess[3],
                    initial_guess[4],
                ]
            else:
                # We use the estimates for day i as the initial guess for day i+1
                initial_guess = epara

            # Regression model
            def modelfun(x, mesor, cos_coeff, sin_coeff, alpha, hrps):
                return (
                    mesor
                    + cos_coeff * x[:, 0]
                    + sin_coeff * x[:, 1]
                    + alpha * x[:, 2]
                    + hrps * x[:, 3]
                    + alpha * hrps * x[:, 4]
                )

            # Peform a nonlinear regression to estiamte the parameters
            # 'epara' represents the mean estimates, and 'cov_matrix' represents the uncertainty estimates.
            params, cov_matrix = curve_fit(
                modelfun, xmatrix, heart_rate2, p0=initial_guess
            )
            epara = params

            # Compute the proability density function of the parameters
            # here, we approximate the probability density function of circadian parameters (e.g., circadian mesor, phase and amplitude)
            # and HRpS estimate with Monte Carlo Methods.

            # The distribution of the estimated parameters. Note that the distribution of parameters are assuemd to follow Gaussian.
            # This is a fundemental assumption used in regression problems (e.g., Gavin 2020).
            samples = np.random.multivariate_normal(epara, cov_matrix, size=10**5)

            parameter1 = samples[
                :, 0
            ]  # Samples of mesor * (1-autocorrelation strength)
            parameter2 = samples[
                :, 1
            ]  # Samples of coefficient of first-order cosine term * (1- autocorr. strength)
            parameter3 = samples[
                :, 2
            ]  # Samples of coefficient of first-order sine term * (1- autocorr. strength)
            parameter4 = samples[:, 3]  # Samples of autocorr. strength (alpha)
            parameter5 = samples[
                :, 4
            ]  # Samples of heart rate increases per one step (HRpS)

            # Remove samples with unrealistic values.
            # Note that the mesor and HRpS should be greater than zero, and the autocorr. strength (alpha) should be between 0 and 1.
            # However, because the support of Gaussian distrubiton is (-infinite, infinite), their samples can have unrealistic values.
            # Thus, here, we remove the samples with unrealistic values.

            # Remove mesor samples with unrealistic values.
            para1 = parameter1
            parameter1 = parameter1[para1 >= 0]
            parameter2 = parameter2[para1 >= 0]
            parameter3 = parameter3[para1 >= 0]
            parameter4 = parameter4[para1 >= 0]
            parameter5 = parameter5[para1 >= 0]

            # Remove alpha samples with unrealistic values
            para4 = parameter4
            parameter1 = parameter1[para4 >= 0]
            parameter2 = parameter2[para4 >= 0]
            parameter3 = parameter3[para4 >= 0]
            parameter4 = parameter4[para4 >= 0]
            parameter5 = parameter5[para4 >= 0]

            # Note that if alpha value is very close to 1, unrealistic values of samples of mesor, cosine and sine coefficients can be generated
            # when we obtain them by dividing parameter1, 2, and 3 by parameter 4. Thus, here, we use 0.99 instead of 1 when deciding the unrealistic samples of alpha.
            para41 = parameter4
            parameter1 = parameter1[para41 <= 0.99]
            parameter2 = parameter2[para41 <= 0.99]
            parameter3 = parameter3[para41 <= 0.99]
            parameter4 = parameter4[para41 <= 0.99]
            parameter5 = parameter5[para41 <= 0.99]

            # Remove HRpS samples with unrealistic values.
            ppara5 = parameter5
            parameter1 = parameter1[ppara5 >= 0]
            parameter2 = parameter2[ppara5 >= 0]
            parameter3 = parameter3[ppara5 >= 0]
            parameter4 = parameter4[ppara5 >= 0]
            parameter5 = parameter5[ppara5 >= 0]

            samples = np.column_stack(
                (parameter1, parameter2, parameter3, parameter4, parameter5)
            )

            # By dividing parameter 1, 2, and 3 by parameter 4, we finally obtain samples of mesor, cosine and sine coefficients.
            # The 1st column of tsamples: samples of mesor estimates
            # The 2nd column of tsamples: samples of cosine term estimates
            # The 3rd column of tsampels: samples of sine term estimates
            # The 4th column of tsamples: samples of alpha estimates
            # The 5th column of tsamples: samples of HRpS estimates
            tsamples = np.column_stack(
                (
                    samples[:, 0] / (1 - samples[:, 3]),
                    samples[:, 1] / (1 - samples[:, 3]),
                    samples[:, 2] / (1 - samples[:, 3]),
                    samples[:, 3],
                    samples[:, 4],
                )
            )

            # Mesor samples
            mesor_samples = tsamples[:, 0]
            mesor_mean = np.mean(mesor_samples)
            mesor_std = np.std(mesor_samples)

            # Circadian amplitude samples
            # Here, we compute the amplitude samples using the samples of cosine term and sine term
            amp_samples = np.sqrt(np.sum(tsamples[:, 1:3] ** 2, axis=1))
            amp_mean = np.mean(amp_samples)
            amp_std = np.std(amp_samples)

            # Alpha samples
            alpha_samples = tsamples[:, 3]
            alpha_mean = np.mean(alpha_samples)
            alpha_std = np.std(alpha_samples)

            # HRpS samples
            hrps_samples = tsamples[:, 4]
            hrps_mean = np.mean(hrps_samples)
            hrps_std = np.std(hrps_samples)

            # Phase samples
            # Here, we compute the circadian phase samples using the samples of cosine term and sine term
            cosvalues = tsamples[:, 1] / amp_samples
            sinvalues = tsamples[:, 2] / amp_samples

            phase_samples = np.zeros(len(cosvalues))

            for kk in range(len(cosvalues)):
                sol = angleCalc(sinvalues[kk], cosvalues[kk], "rad")
                sol = sol + np.pi

                while sol < 0:
                    sol = sol + 2 * np.pi

                while sol >= 2 * np.pi:
                    sol = sol - 2 * np.pi

                phase_samples[kk] = sol

            phase_mean = np.angle(np.sum(np.exp(1j * phase_samples)))
            phase_mean = np.mod(phase_mean, 2 * np.pi)
            phase_est = np.mod(((24 / (2 * np.pi)) * phase_mean), 24)
            int_phase, d_phase = divmod(phase_est, 1)
            minute_str = str(int(np.floor(d_phase * 60)))
            if len(minute_str) == 1:
                minute_str = "0" + minute_str
            phase_est_str = str(int(int_phase)) + ":" + minute_str
            phase_mean = phase_est_str

            phase_std = circstd(phase_samples)
            phase_std = (24 / (2 * np.pi)) * phase_std

            num_points = len(hr_avg[:, 0])

            python_datetime = (
                datetime.fromordinal(int(dmy_hr[i + 1]))
                + timedelta(days=np.float64(dmy_hr[i + 1] % 1))
                - timedelta(days=366)
            )

            ALSMoutputs.append(
                [
                    python_datetime,
                    mesor_mean,
                    mesor_std,
                    amp_mean,
                    amp_std,
                    phase_mean,
                    phase_std,
                    hrps_mean,
                    hrps_std,
                    alpha_mean,
                    alpha_std,
                    num_points,
                    step_count,
                ]
            )

    # Create the output DataFrame, 'ALSMoutputs'.
    ALSMoutputs = np.array(ALSMoutputs)
    ALSMcolumns = [
        "date",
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
    ALSMoutputs = pd.DataFrame(ALSMoutputs, columns=ALSMcolumns)

    return dmy_hr, ALSMoutputs


def remove_sleep(Thr, Tsleep):
    """This function is used to remove heart rate data collected during sleep episodes.

    Inputs
    ▪ Thr: numpy array containing heart rate data with timestamps.
    ▪ Tsleep: numpy array containing sleep data with timestamps.

    Outputs
    ▪ new_Thr: numpy array with sleep data removed.

    Information about input and output type
    ▪ Thr: numpy array. The type of each element is float.
    ▪ Tsleep: numpy array. The type of each element is float.
    ▪ new_Thr: numpy array. The type of each element is float.
    """
    new_Thr = []

    # Account for the first part of the heart rate data
    v = np.where(Tsleep[:, 1] > 0)[0]

    if len(v) > 0:
        new_Thr = Thr[Thr[:, 0] < Tsleep[v[0], 0]]

    # Take the difference
    two_hours_in_a_day = 2 / 24
    Tasleep = Tsleep[Tsleep[:, 1] > 0]
    dsleep = np.diff(Tasleep[:, 0])
    dsleep_g2 = dsleep > two_hours_in_a_day

    start_times = Tasleep[np.append(False, dsleep_g2), 0]
    end_times = Tasleep[np.append(dsleep_g2, False), 0]

    wake_periods = np.column_stack((end_times, start_times))

    for i in range(len(wake_periods)):
        new_Thr = np.vstack(
            (
                new_Thr,
                Thr[
                    (Thr[:, 0] > wake_periods[i, 0]) & (Thr[:, 0] < wake_periods[i, 1])
                ],
            )
        )

    if len(v) > 0:
        new_Thr = np.vstack((new_Thr, Thr[Thr[:, 0] > Tsleep[v[-1], 0]]))

    return new_Thr


def constant_steps_filter2(hr_times, hr_values, steps_times, steps_values, M):
    """This function is used to remove heart rate data collected during periods when the step count is consecutively zero more than M minutes.

    Inputs
    ▪ hr_times: The timestamps of the heart rate data.
    ▪ hr_values: The heart rate values of the input heart rate data.
    ▪ steps_times: The timestamps of the step data.
    ▪ steps_values: The step count values of the input step count data.
    ▪ M: The parameter used to decide whether periods with zero step count should be excluded or not. In this analysis, M is set to 120 minutes, following the previous work (Bowman et al., 2021).

    Outputs
    ▪ new_hr_times: The timestamps of the heart rate data with sleep data removed.
    ▪ new_hr_values: The heart rate values of the heart rate data with sleep data removed.

    Information about input and output type
    ▪ hr_times: numpy array. The type of each element is float.
    ▪ hr_values: numpy array. The type of each element is float.
    ▪ steps_times: numpy array. The type of each element is float.
    ▪ steps_values: numpy array. The type of each element is float.
    ▪ M: Integer
    ▪ new_hr_times: numpy array. The type of each element is float.
    ▪ new_hr_values: numpy array. The type of each element is float.
    """
    s_length = len(steps_times)
    is_zero = False
    starts = []
    ends = []

    # Find all segments of zeros
    for i in range(s_length):
        if not is_zero:
            if not steps_values[i] and i < (s_length - 1):
                starts.append(steps_times[i])
                is_zero = True
        elif not steps_values[i]:
            if i == s_length - 1:
                ends.append(steps_times[-1])
            continue
        else:
            ends.append(steps_times[i - 1])
            is_zero = False

    segment_lengths = (np.array(ends) - np.array(starts)) * 1440
    v = np.where(segment_lengths > M)[0]
    remove_segments = np.vstack((np.array(starts)[v], np.array(ends)[v])).T

    if v.size == 0:
        new_hr_times = hr_times
        new_hr_values = hr_values
    else:
        for i in range(len(v)):
            mask = (hr_times >= remove_segments[i, 0]) & (
                hr_times <= remove_segments[i, 1]
            )
            hr_values = hr_values[~mask]
            hr_times = hr_times[~mask]

        new_hr_times = hr_times
        new_hr_values = hr_values

    return new_hr_times, new_hr_values


def angleCalc(S, C, out_mode="deg"):
    """This function is used to compute the angle from the given sine and cosine values.

    Inputs
    ▪ S: The given sine value.
    ▪ C: The given cosine value.
    ▪ out_mode: if out_mode = 'deg', the unit of the computed angle is degree. if out_mod = 'rad', the unit of the computed angle is radian.

    Outputs
    ▪ theta: The computed angle.

    Information about input and output type
    ▪ S: float.
    ▪ C: float.
    ▪ out_mode: str.
    ▪ theta: float.
    """
    if out_mode == "deg":
        cons = 180 / np.pi
    else:
        cons = 1

    theta = np.arcsin(S)

    if C < 0:
        if S > 0:
            theta = np.pi - theta
        elif S < 0:
            theta = -np.pi - theta
        else:
            theta = theta + np.pi

    theta = theta * cons
    return theta
