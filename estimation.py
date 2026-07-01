"""Functions to perform the nonlinear state estimation of the circadian phase using the LSKF algorithm."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.integrate import solve_ivp
from scipy.interpolate import InterpolatedUnivariateSpline

from .circadian_extraction import constant_steps_filter2


class TimeUpdateInstance:
    """This class is used to implement the time update step."""

    def __init__(self):
        """Update instance initializer."""
        self.k_noise = None
        self.dim = 0
        self.time_interval = 0
        self.light = None
        self.x_mean = None
        self.level_set_span = None
        self.make_fun = [True, False]

    @classmethod
    def initialize(cls):
        """Initialize the instances."""
        return cls()

    @classmethod
    def define_instance(
        cls,
        k_noise,
        dim,
        time_interval,
        light,
        x_mean,
        level_set_span,
        make_fun,
    ):
        """Assign specific values to the instances."""
        instance = cls()
        instance.k_noise = k_noise
        instance.dim = dim
        instance.time_interval = time_interval
        instance.light = light
        instance.x_mean = x_mean.reshape(dim, 1)
        instance.level_set_span = level_set_span
        instance.make_fun = make_fun
        return instance

    def modify(self, tspan, x_mean, level_set_span, make_fun):
        """Modify the instances."""
        self.time_interval = tspan
        dim = self.dim
        self.x_mean = x_mean.reshape(dim, 1)
        self.level_set_span = level_set_span
        self.make_fun = make_fun
        return self

    def return_k_noise(self):
        """Return the values assigned to the instances."""
        return self.k_noise

    def return_dim(self):
        return self.dim

    def return_time_interval(self):
        return self.time_interval

    def return_light(self):
        return self.light

    def return_x_mean(self):
        return self.x_mean

    def return_level_set_span(self):
        return self.level_set_span

    def return_make_fun(self):
        return self.make_fun


class MeasurementInstance:
    """This class is used to implement the measurement update step."""

    # Initialize the instances.
    def __init__(self):
        self.k_observe = None
        self.time_interval = None
        self.hr_phase = None
        self.measurement_fun = None

    @classmethod
    def initialize(cls):
        return cls()

    # Assign specific values to the instances.
    @classmethod
    def define(cls, k_observe, time_interval, hr_phase, measurement_fun):
        instance = cls()
        instance.k_observe = k_observe
        instance.time_interval = time_interval
        instance.hr_phase = hr_phase
        instance.measurement_fun = measurement_fun
        return instance

    # Return the values assigned to instances.
    def return_k_observe(self):
        return self.k_observe

    def return_time_interval(self):
        return self.time_interval

    def return_hr_phase(self):
        return self.hr_phase

    def return_measurement_fun(self):
        return self.measurement_fun


def lskf(time_instance: TimeUpdateInstance, measurement_inst: MeasurementInstance):
    """This function is used to conduct the time-update and the measurment-update step.

    Inputs
    ▪ time_instance: The instances defined in the class "TimeUpdateInstance"
    ▪ measurement_inst: The instances defined in the class "MeasurementInstance"

    Outputs
    ▪ xM_phase: The state vector at the time of the circadiam minimum.
    ▪ xM_init: The state vector at the last time point in the current loop. Those will be used as an initial condition of the time-update step in the next loop.

    Information about input and output type
    ▪ time_instance: instances.
    ▪ measurement_inst: instances.
    ▪ xM_phase: numpy array. The type of each element is float.
    ▪ xM_init: The type of each elemtn is float.
    """
    global model_phase_est, model_phase_std, X_std

    k_observe = measurement_inst.k_observe
    hr_phase = measurement_inst.hr_phase

    time_interval = time_instance.time_interval
    t_start = time_interval[0]
    t_end = time_interval[-1]

    if pd.isnull(k_observe) or pd.isnull(hr_phase):
        # Time update only (Propagate for 24h without measurement update - i.e. no HR, yes Steps data)
        t_phase, xM_phase, xM_init, measurement_inst = avg_vel_time_update(
            time_instance, measurement_inst
        )
        phase = np.mod(t_phase, 24)

        model_phase_est.append(phase)
        model_phase_std.append(find_phase_std(measurement_inst, xM_phase))
    else:
        # Time update (Before phase correction)
        t_phase, xM_phase, xM_init, measurement_inst = avg_vel_time_update(
            time_instance, measurement_inst
        )

        # Save predicted phase estimate and error
        model_phase_std.append(find_phase_std(measurement_inst, xM_phase))
        phase = np.mod(t_phase, 24)
        model_phase_est.append(phase)

        # Measurement update step
        x_corrected, M_corrected = measurement_update(measurement_inst, xM_phase)
        xM_phase = np.column_stack((x_corrected, M_corrected))

        # Time update (After phase correction)
        t_pha = measurement_function(measurement_inst, x_corrected) + 1
        phase_corrected = t_pha + t_start
        time_interval_new = np.arange(phase_corrected, t_end, 1 / 60)
        make_fun = [False, True]

        time_instance = TimeUpdateInstance.modify(
                                            time_instance, time_interval_new, x_corrected, M_corrected, make_fun
                                        )
        
        _, _, xM_init, measurement_inst = avg_vel_time_update(
                                            time_instance, measurement_inst
                                        )

    return xM_phase, xM_init, measurement_inst


def avg_vel_time_update(
    time_instance: TimeUpdateInstance, measurement_inst: MeasurementInstance
):
    """This function is used to conduct the time-update step. Specifically, it solves the ordinary differential equations of the circadian clock,
    derived using the level-setp approach.

    Inputs
    ▪ time_instance: The instances defined in the class "TimeUpdateInstance"

    Outputs
    ▪ t_phase: The predicted time of the circadian minimum of the variable x.
    ▪ xM_phase: The state vector at the time of the circadiam minimum.
    ▪ xM_init: The state vector at the last time point in the current loop. Those will be used as an initial condition of the time-update step in the next loop.

    Information about input and output type
    ▪ time_instance: instances.
    ▪ t_phase: float.
    ▪ xM_phase: numpy array. The type of each element is float.
    ▪ xM_init: The type of each elemtn is float.
    """
    # Assign the values in the instances to the variables.
    k_noise = time_instance.k_noise
    light = time_instance.light
    time_interval = time_instance.time_interval
    x_mean = time_instance.x_mean
    M = time_instance.level_set_span
    make_fun = time_instance.make_fun

    # Solve the ordinary differential equations.
    try:
        tspan = [time_interval[0], time_interval[-1]]

        # Concatenate the mean variables and the covariance-variance avariables.
        x_and_M = np.concatenate((x_mean, M), axis=1)

        # Assign the values in the instances to the variables.
        new_fun = make_fun[0]
        modify_fun = make_fun[1]

        dim = k_noise.shape[0]

        # Propagate the system forward
        x_and_M = np.reshape(x_and_M, x_and_M.shape[0] * x_and_M.shape[1])
        sol = solve_ivp(
            fun=lambda t, y: dxMdt(t, y, k_noise, light),
            t_span=tspan,
            y0=x_and_M,
            t_eval=time_interval,
            method="RK45",
            dense_output=True,
            max_step=0.1,
        )
        y = np.transpose(sol.y)
        t = np.transpose(sol.t)

        minx_idx = np.argmin(y[:, 0])
        circ_phase = y[minx_idx, :]
        t_phase = time_interval[minx_idx]

        xM_phase = np.array(circ_phase.reshape((dim, dim + 1)))
        xM_init = np.array(y[-1, :].reshape((dim, dim + 1)))

        # Create or modify interpolation function
        if new_fun and not modify_fun:
            measurement_inst = interpolate_data(t, y, dim, measurement_inst)
        elif not new_fun and modify_fun:
            measurement_inst = modify_measurement_fun(t, y, dim, measurement_inst)

    except:
        if len(time_interval) > 0:
            t_phase = tspan[0]
        else:
            t_phase = None

        x_and_M = np.concatenate((x_mean, M), axis=1)
        xM_phase = x_and_M
        xM_init = x_and_M

    return t_phase, xM_phase, xM_init, measurement_inst


def dxMdt(t, y, k_noise, light):
    """This function is used to define the ordinary differential equations. The function output is used in the function 'avg_vel_time_update'.

    Inputs
    ▪ t: time
    ▪ y: variable
    ▪ k_noise: the noise level
    ▪ light: the light level

    Outputs
    ▪ dxMdt: the ordinary differential equations.

    Information about input and output type
    ▪ t: float.
    ▪ y: numpy array. The type of each element is float.
    ▪ k_noise: numpy array. The type of each element is float.
    ▪ light: numpy array. The type of each element is float.
    ▪ dxMdt: numpy array. The type of each element is float.
    """
    x_and_M = np.reshape(y, (k_noise.shape[0], k_noise.shape[0] + 1))
    x_mean = x_and_M[:, 0]
    dim = len(x_mean)
    M = x_and_M[:, 1 : (dim + 1)]

    dx_meandt = np.zeros(dim)
    dMdt = np.zeros((dim, dim))

    # Find the average velocity (velocity of the Gaussian ellipsoid mean)
    for i in range(dim):
        x_plus_span1 = x_mean + M[:, i]
        x_plus_span2 = x_mean - M[:, i]
        v_mean_plus_span1 = simpler_circadian(t, x_plus_span1, light)
        v_mean_plus_span2 = simpler_circadian(t, x_plus_span2, light)
        dx_meandt += 0.5 * (1 / dim) * (v_mean_plus_span1 + v_mean_plus_span2)

    # Find the velocity of the points on the level set
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = 1
        x_plus_span = x_mean + M[:, j]
        xi_velocity = simpler_circadian(t, x_plus_span, light)
        dxidt = xi_velocity - dx_meandt + 0.5 * np.dot(np.dot(k_noise, np.linalg.pinv(np.transpose(M))), e)
        dMdt[:, j] = dxidt

    # Return ODE output
    dx_meandt = dx_meandt.reshape(dim, 1)
    dxMdt = np.hstack((dx_meandt, dMdt))
    dxMdt = dxMdt.reshape(dim * (dim + 1))

    return dxMdt


def simpler_circadian(t, y, light):
    """This function includes the ordinary differential equations of the circadian clock.

    Inputs
    ▪ t: time
    ▪ y: variable
    ▪ light: the light level

    Outputs
    ▪ np.array(dydt): the ordinary differential equations.

    Information about input and output type
    ▪ t: float.
    ▪ y: numpy array. The type of each element is float.
    ▪ light: numpy array. The type of each element is float.
    ▪ np.array(dydt): numpy array. The type of each element is float.
    """
    x, xc, n = y

    # Define parameters
    try:
        I = light[int(np.floor(t * 60 / 5)) % len(light)]
    except:
        I = light[-1]

    alp0 = 0.05
    bet = 0.0075
    G = 33.75
    p = 0.6
    k = 0.55
    I0 = 9500
    tau = 24.2
    mu = 0.23

    alpha = alp(I, I0, alp0, p)
    Bhat = G * (1 - n) * alpha
    B = Bhat * (1 - 0.4 * x) * (1 - 0.4 * xc)

    # ODEs
    dxdt = (np.pi / 12) * (xc + B)
    dxcdt = (np.pi / 12) * (
        mu * (xc - (4 * (xc**3)) / 3) - x * ((24 / (0.99669 * tau)) ** 2 + k * B)
    )
    dndt = 60 * (alpha * (1 - n) - bet * n)
    dydt = [dxdt, dxcdt, dndt]

    return np.array(dydt)


def alp(I, I0, alp0, p):
    """This function compute the effect of external cues (e.g., activity or light) on the photic neurons. See Kim et al., SIAP 2023 or Forger et al., JBR 1999 for details.
    It is used in the function 'simpler_circadian'.

    Inputs
    ▪ I: light intensity or activity level.
    ▪ I0: A model parameter. See Kim et al., SIAP 2023 or Forger et al., JBR 1999 for details.
    ▪ alp0:  A model parameter. See Kim et al., SIAP 2023 or Forger et al., JBR 1999 for details.
    ▪ p: A model parameter. See Kim et al., SIAP 2023 or Forger et al., JBR 1999 for details.

    Outputs
    ▪ alpha: The effect external cues on the photic nuerons. See Kim et al., SIAP 2023 or Forger et al., JBR 1999 for details.

    Information about input and output type
    ▪ I: float.
    ▪ I0: float.
    ▪ alp0: float.
    ▪ p: float.
    ▪ alpha: float.
    """
    alpha = alp0 * ((I / I0) ** p)
    return alpha


def raw_model_output(
    raw_model_time_instance: TimeUpdateInstance,
    raw_model_measurement_inst: MeasurementInstance,
):
    """This function is used to estimate the circadina phase only solving the ordinary differential equations (i.e., without the measurenet update step).

    Inputs
    ▪ time_instance: The instances defined in the class "TimeUpdateInstance"

    Outputs
    ▪ t_phase: The time of the circadiam mininum computed only solving the ordinary differential equations.
    ▪ raw_xM_phase: The variable values at the moment of the circadian minimum.
    ▪ raw_xM_init: The variable values at the last point of the current loop. This will be used as an initial condition in the next loop.

    Information about input and output type
    ▪ time_instance: The instances defined in the class "TimeUpdateInstance"
    ▪ t_phase: float.
    ▪ raw_xM_phase: numpy array. The type of each element is float.
    ▪ raw_xM_init: numpy array. The type of each element is float.
    """
    t_phase, xM_phase, xM_init, raw_model_measurement_inst = avg_vel_time_update(
        raw_model_time_instance, raw_model_measurement_inst
    )
    raw_xM_phase = xM_phase
    raw_xM_init = xM_init

    t_phase = t_phase % 24

    return t_phase, raw_xM_phase, raw_xM_init, raw_model_measurement_inst


def interpolate_data(t, y, dim, measurement_inst: MeasurementInstance):
    """This function is used to define the interpolation function.

    Inputs
    ▪ t: The time interval.
    ▪ y: The variable values.
    ▪ dim: the dimension number used to reshape y for the interpolation.

    Outputs
    ▪ The interpolation function 'measurement_fun.p'.

    Information about input and output type
    ▪ t: numpy array. The type of each element is float.
    ▪ y: numpy array. The type of each element is float.
    ▪ dim: integer.
    """
    # Construct the interpolation function that will be used to covert the variable values to the corresponding time.
    # This interolation function is needed to perform the measurement-update step.
    t_start = t[0]
    t = t - t_start
    angle_sample = np.zeros(len(t))

    for i in range(len(t)):
        y_reshaped = np.reshape(y[i, :], (dim, dim + 1))
        angle_sample[i] = np.array(convert_to_angle(y_reshaped[0:2, 0]))

    sorted_ang = np.sort(angle_sample)
    sorted_t = np.zeros(len(t))

    for j in range(len(t)):
        sorted_t[np.where(angle_sample[j] == sorted_ang)[0][0]] = t[j]

    fun = InterpolatedUnivariateSpline(sorted_ang, sorted_t)

    measurement_inst.measurement_fun = fun

    # save interpolation function into a file
    # pickle.dump(fun, open(subject_ID + "_measurement_fun.p", "wb"))

    return measurement_inst


def measurement_function(measurement_inst: MeasurementInstance, x_mean):
    """The measurement function used in the measurment update step.

    Inputs
    ▪ x_mean: The variable values

    Outputs
    ▪ phase: the time corresponding to the variable values.

    Information about input and output type
    ▪ x_mean: numpy array. The type of each element is float.
    ▪ phase: float.
    """
    fun = measurement_inst.measurement_fun
    angle = convert_to_angle(x_mean)
    phase = fun(angle) - 1

    return phase


def measurement_update(measurement_inst, xM_phase):
    """This function is used to perform the measurment-update step.

    Inputs
    ▪ measurement_inst: The instances needed to perform the measurment-update step.
    ▪ XM_phase: The state vector at the time of the circadiam minimum.

    Outputs
    ▪ x_corrected: The corrected mean state vector at the time of the circadian minimum.
    ▪ M_corrected: The corrected covariance matrix at the time of the circadian minimum.

    Information about input and outpyt type
    ▪ measurement_inst: instance
    ▪ XM_phase: numpy array. The type of each element is float.
    ▪ x_corrected: numpy array. The type of each element is float.
    ▪ M_corrected: numpy array. The type of each element is float.
    """
    # Assign the instance values to variables.
    measurement = measurement_inst.hr_phase
    measurement_fun = measurement_inst.measurement_fun
    measurement_noise = measurement_inst.k_observe

    # Perform the square root cubature measurement update
    x_corrected, M_corrected = square_root_cubature_measurement_update(
        xM_phase, measurement, measurement_fun, measurement_noise
    )

    return x_corrected, M_corrected


def square_root_cubature_measurement_update(
    xS0, measurement, measurement_fun, measurement_noise
):
    """This function is sued to perform the measurement update of the CD-CKF in square-root form.
    This function is used in the function 'measurement_update' described above.

    Inputs
    ▪ xS0: The state vector predicted in the time-update step.
    ▪ measurement: The newly estimated time of the circadiam minimum in heart rate.
    ▪ measurement_fun: The function 'measurement_function' defined above.
    ▪ measurement_noise: the measurement noise.

    Outputs
    ▪ xS_corrected: The corrected mean state vector at the time of the circadian minimum.
    ▪ M_corrected: The corrected covariance matrix at the time of the circadian minimum.

    Information about input and output type
    ▪ xS0: numpy array. The type of each element is float.
    ▪ measurement: float.
    ▪ measurement_fun: The function 'measurement_function' defined above.
    ▪ measurement_noise: float.
    ▪ xS_corrected: The type of each element is float.
    ▪ M_corrected:  The type of each element is float.
    """
    if measurement_noise.size == 1:
        Rsqrt = np.sqrt(measurement_noise)
    else:
        Rsqrt = np.linalg.cholesky(
            measurement_noise
        ).T  # Cholesky decomposition (lower triangular)

    nx = xS0.shape[0]
    xkk1 = xS0[:, 0]
    Skk1 = xS0[:, 1:]

    nz = np.size(measurement_fun(convert_to_angle(xkk1)) - 1)

    nPts = 2 * nx
    sqrt_nx = np.sqrt(nx)
    identity_matrix = np.eye(nx)
    QPtArray = sqrt_nx * np.hstack((identity_matrix, -identity_matrix))

    Xi = np.tile(xkk1, (nPts, 1)).T + np.dot(Skk1, QPtArray)
    # Finds quadrature points.
    Zi = np.zeros((nz, nPts))
    for j in range(nPts):
        Zi[:, j] = measurement_fun(convert_to_angle(Xi[:, j])) - 1

    # Finds expected measurement (Update: accommodates measurement function that only takes a single state variable.)
    zkk1 = np.sum(Zi, axis=1) / nPts  # zkk1 represents y_bar

    # Finds averaged measurement
    X = (Xi - xkk1.reshape(-1, 1)) / np.sqrt(nPts)
    Z = (Zi - zkk1.reshape(-1, 1)) / np.sqrt(nPts)

    qr_top = np.append(Z, Rsqrt)
    qr_bottom = np.hstack((X, np.zeros((nx, nz))))

    combined_matrix = np.vstack((qr_top, qr_bottom))

    Q, R = la.qr(combined_matrix.T, mode="economic")

    S = R.T
    X = S[:nz, :nz]
    Y = S[nz:, :nz]
    Z = S[nz:, nz:]

    G = np.dot(Y, np.linalg.inv(X))

    xkk = xkk1 + np.dot(G, (measurement - zkk1))

    # Reformat output:
    xS_corrected = xkk  # Corrected average and square root covariance matrix
    M_corrected = Z  # Corrected covariance matrix

    return xS_corrected, M_corrected


def modify_measurement_fun(t, y, dim, measurement_inst: MeasurementInstance):
    """This function modifies the interpolation function after the measurement-update step.
    Note that the measurement-update step adjusts the solution trajectory of the variables.
    Therefore, the interpoaltion function contruscted based on the solution trajectory need to be adjusted.

    Inputs
    ▪ t: The time interval.
    ▪ y: The variable values.
    ▪ dim: the dimension number used to reshape y for the interpolation.

    Outputs
    ▪ The interpolation function 'measurement_fun.p'.

    Information about input and output type
    ▪ t: numpy array. The type of each element is float.
    ▪ y: numpy array. The type of each element is float.
    ▪ dim: integer.
    """
    # Import the information about the existing interpolation function.
    # fun = pickle.load(open("measurement_fun.p", "rb"))
    # fun = pickle.load(open(subject_ID + "_measurement_fun.p", "rb"))
    fun = measurement_inst.measurement_fun

    # Modify the interpolation function.
    t = np.mod(t, 24)
    ang_prev = fun._data[0]
    t_prev = fun._data[1]
    ang = np.zeros(len(y))

    for i in range(len(ang)):
        y_reshaped = np.reshape(y[i, :], (dim, dim + 1))
        ang[i] = np.array(convert_to_angle(y_reshaped[0:2, 0]))

    t_phase = np.mod(t[0], 24)
    idx = np.where(t_prev < t_phase)[0]

    t_new = np.concatenate((t_prev[idx], t))
    ang_new = np.concatenate((ang_prev[idx], ang))

    sorted_ang = np.sort(ang_new)
    sorted_t = np.zeros(len(sorted_ang))

    for j in range(len(t_new)):
        sorted_t[np.where(ang_new[j] == sorted_ang)[0][0]] = t_new[j]

    fun_new = InterpolatedUnivariateSpline(sorted_ang, sorted_t)

    measurement_inst.measurement_fun = fun_new
    # pickle.dump(fun, open("measurement_fun.p", "wb"))  # save it into a file
    # pickle.dump(fun, open(subject_ID + "_measurement_fun.p", "wb"))  # save it into a file

    return measurement_inst


def import_hr_phase(hr_regression_results):
    """This function extracts the estimates of the time of the circadian minimum in heart rate from the output of the ALSM algorithm.

    Input
    ▪hr_regression_results: The ALSM output.

    Output
    ▪hr_phase: The mean haert rate phase.
    ▪phase_std: The unceritayt of the heart rate phase.

    Information about input and output type
    ▪hr_regression_results: pandas DataFrame.
    ▪hr_phase: float.
    ▪hr_phase: float.
    """
    data = hr_regression_results

    # Extract start and end dates.
    start_day = pd.to_datetime(data.iloc[0, 0]).date()
    end_day = pd.to_datetime(data.iloc[-1, 0]).date()
    num_sim_days = (end_day - start_day).days + 1

    # Extract date strings from the data.
    datestr = data["date"]
    # Initialize arrays for heart rate phase and uncertainty.
    hr_phase = np.zeros(num_sim_days)
    phase_std = np.zeros(num_sim_days)

    # Loop through each simulated day.
    for i in range(num_sim_days):
        date_to_find = datestr[i]

        # Find the index corresponding to the current date.
        idx = data.index[data["date"] == date_to_find].tolist()[0]

        # Extract heart rate phase and uncertainty from the data.
        phase_est = data["mean_hr_phase"].loc[idx]
        phase_est = str(phase_est)

        try:
            # Attempt to convert heart rate phase to float.
            date_to_find = datestr[i]
            idx = data.index[data["date"] == date_to_find].tolist()[0]
            # idx = data.index[data["Date"] == date_to_find].tolist()[0]
            phase_est = data["mean_hr_phase"].loc[idx]
            phase_est = str(phase_est)

            hr_phase[i] = float(
                (
                    pd.to_datetime(phase_est, format="%H:%M")
                    - pd.to_datetime("00:00", format="%H:%M")
                ).seconds
                / 3600
            )
            phase_std[i] = float(data.at[idx, "uncertainty_of_hr_phase"])
        except:
            # Set NaN values for phase and uncertainty in case of exceptions.
            hr_phase[i] = None
            phase_std[i] = None

    return hr_phase, phase_std


def convert_to_angle(y):
    """This function adjusts the angle appropriately when creating an interpolation function.

    Input
    ▪y: The state vector.

    Output
    ▪ang: The adjusting angle.

    Information about input and output type
    ▪y: float.
    ▪ang: float.
    """
    x = y[0]
    xc = y[1]
    ang = []

    if (x > 0) and (xc > 0):
        ang = 2 * np.pi - np.arctan2(xc, x)
    elif (x > 0) and (xc <= 0):
        ang = -np.arctan2(xc, x)
    elif (x < 0) and (xc <= 0):
        ang = -np.arctan2(xc, x)
    elif (x < 0) and (xc >= 0):
        ang = 2 * np.pi - np.arctan2(xc, x)
    elif (x > 0) and (xc == 0):
        ang = 0

    return ang


def modify_hr_phase(hr_phase_est, t_phase):
    """This function makes the time difference between the circadian minimum in heart rate and the circadian minimum in limit-cycle oscillator
    less than 12 hours.

    Inputs
    ▪ hr_phase_est: the time of the circadian minimum in heart rate.
    ▪ t_phase: the time of the circadian minimum in limit-cycle oscillator

    Outputs
    ▪ hr_phase_est: the time of the circadian minimum in heart rate, adjusted if needed.

    Information about input and output types
    ▪ hr_phase_est: float.
    ▪ t_phase: float.
    ▪ hr_phase_est: float.
    """
    t_phase = t_phase - 1

    if hr_phase_est > t_phase + 12:
        hr_phase_est = hr_phase_est - 24
    elif hr_phase_est < t_phase - 12:
        hr_phase_est = hr_phase_est + 24

    return hr_phase_est


def convert_steps_to_light(steps, stp_to_act):
    """This function converts activity levels into light levels. See Huang et al., Sleep 2021 for details.

    Inputs
    ▪ steps: The step count data.
    ▪ stp_to_act: A scaling factor. In this analysis, mean activity level is used, following the previouis work (Huang et al., Sleep 2021).

    Outputs
    ▪ light_input: The convered light levels.

    Information about input and output types
    ▪ steps: numpy array. The type of each element is float.
    ▪ stp_to_act: float.
    ▪ light_input: numpy array. The type of each element is float.
    """
    # Assign the input activity data to a variable and preprocess it using the scaling factor, stp_to_act.
    light_input = np.zeros(len(steps))
    activity = np.zeros(len(steps))
    stp = stp_to_act

    for i in range(len(steps)):
        if pd.isnull(steps[i]):
            activity[i] = 0
        else:
            activity[i] = (30 / stp) * steps[i]

    max_activity = max(activity) / 2

    # Convert the activity leves into the light level. Here, the stepwise function is used, following the previous work (Huang et al., Sleep 2021).
    for j in range(len(activity)):
        if activity[j] <= 0:
            light_input[j] = 0
        elif 0 < activity[j] and activity[j] < 0.1 * max_activity:
            light_input[j] = 100
        elif 0.1 * max_activity <= activity[j] and activity[j] < 0.25 * max_activity:
            light_input[j] = 200
        elif 0.25 * max_activity <= activity[j] and activity[j] <= 0.4 * max_activity:
            light_input[j] = 500
        else:
            light_input[j] = 2000

    return light_input


def bin_data(hr_data, steps_data, bin_size, num_day):
    """The function is used for data binning and preprocessing.

    Inputs
    ▪ hr_data: The raw heart rate data.
    ▪ steps_data: The raw step count data.
    ▪ bin_size: The bin size.
    ▪ num_day: The index indicating the date of the data that will undergo data binning and preprocessing.

    Outputs
    ▪ hr_data: The heart rate data after processing.
    ▪ steps_data: The step data after processing.

    Information about input and output types
    ▪ hr_data: numpy array. The type of each element is float.
    ▪ steps_data:  numpy array. The type of each element is float.
    ▪ bin_size: integer
    ▪ num_day: integer
    ▪ hr_data:  numpy array. The type of each element is float.
    ▪ steps_data:  numpy array. The type of each element is float.
    """
    # Process data
    hr_dates = hr_data[:, 0]
    steps_dates = steps_data[:, 0]
    hr_vals = hr_data[:, 1]
    steps_vals = steps_data[:, 1]

    # Save all the days in the interval of data given to loop over
    hr_days = np.floor(hr_dates)
    dmy_hr = np.unique(hr_days)
    dmy_hr = np.arange(dmy_hr[0], dmy_hr[-1] + 2)
    i = num_day

    if num_day == -1:
        start_time = dmy_hr[0] * 60 * 24

        # Remove hr_times and hr_values where steps are zero consecutively for more than 2 hours
        hr_dates, hr_vals = constant_steps_filter2(
            hr_dates, hr_vals, steps_dates, steps_vals, 120
        )

        # Load steps information for that day
        steps_times = steps_dates[
            (steps_dates >= dmy_hr[0]) & (steps_dates < dmy_hr[1])
        ]
        steps_values = steps_vals[
            (steps_dates >= dmy_hr[0]) & (steps_dates < dmy_hr[1])
        ]

        # Load heart rate data for the specific day
        hr_times = hr_dates[(hr_dates < dmy_hr[1]) & (hr_dates >= dmy_hr[0])]
        hr_values = hr_vals[(hr_dates < dmy_hr[1]) & (hr_dates >= dmy_hr[0])]

        # Initialize the output array
        hr_data = np.zeros((24 * 60 // bin_size, 2))
        steps_data = np.zeros((24 * 60 // bin_size, 2))
        hr_data[:, 0] = np.arange(bin_size, 24 * 60 + 1, bin_size)
        steps_data[:, 0] = np.arange(bin_size, 24 * 60 + 1, bin_size)
    else:
        start_time = dmy_hr[i + 1] * 60 * 24

        # Remove hr_times and hr_values where steps are zero consecutively for more than 2 hours
        hr_dates, hr_vals = constant_steps_filter2(
            hr_dates, hr_vals, steps_dates, steps_vals, 120
        )

        # Load steps information for that day
        steps_times = steps_dates[
            (steps_dates >= dmy_hr[i + 1]) & (steps_dates < dmy_hr[i + 2])
        ]
        steps_values = steps_vals[
            (steps_dates >= dmy_hr[i + 1]) & (steps_dates < dmy_hr[i + 2])
        ]

        # Load heart rate data for the specific day
        hr_times = hr_dates[(hr_dates >= dmy_hr[i + 1]) & (hr_dates < dmy_hr[i + 2])]
        hr_values = hr_vals[(hr_dates >= dmy_hr[i + 1]) & (hr_dates < dmy_hr[i + 2])]

        # Initialize the output array
        hr_data = np.zeros((24 * 60 // bin_size, 2))
        steps_data = np.zeros((24 * 60 // bin_size, 2))
        hr_data[:, 0] = np.arange(
            24 * 60 * (num_day - 1) + bin_size, 24 * 60 * num_day + 1, bin_size
        )
        steps_data[:, 0] = np.arange(
            24 * 60 * (num_day - 1) + bin_size, 24 * 60 * num_day + 1, bin_size
        )

    # Check if steps data is empty (or <= 20 measurements)
    if len(steps_times) <= 20:
        return np.array([]), np.array([])

    # Convert the times data to minutes
    hr_times = hr_times * 24 * 60 - start_time
    steps_times = steps_times * 24 * 60 - start_time
    raw_steps_data = np.column_stack((steps_times, steps_values))
    raw_hr_data = np.column_stack((hr_times, hr_values))

    # Find all unique binned times for HR data
    hr_avg, _, idx_hr = np.unique(
        np.floor(raw_hr_data[:, 0] / bin_size), return_index=True, return_inverse=True
    )

    # Average HR measurements in the same bin
    val_hr = np.bincount(idx_hr, weights=raw_hr_data[:, 1]) / np.bincount(idx_hr)

    # Repeat the same for steps data
    steps_avg, _, idx_steps = np.unique(
        np.floor(raw_steps_data[:, 0] / bin_size),
        return_index=True,
        return_inverse=True,
    )
    val_steps = np.bincount(idx_steps, weights=raw_steps_data[:, 1]) / np.bincount(
        idx_steps
    )
    steps_avg = steps_avg + 1

    # Fill in the Heart rate and Steps data for the given day
    for t in range(1, 24 * 60 // bin_size + 1):
        try:
            if t in hr_avg:
                hr_data[t - 1, 1] = val_hr[np.where(hr_avg == t)[0][0]]
            else:
                hr_data[t - 1, 1] = 0
        except:
            hr_data[t - 1, 1] = 0

        try:
            if t in steps_avg:
                steps_data[t - 1, 1] = val_steps[np.where(steps_avg == t)[0][0]]
            else:
                steps_data[t - 1, 1] = 0
        except:
            steps_data[t - 1, 1] = 0

    return hr_data, steps_data


def datestr(time):
    """This function converts the time from numerical representation to the 'HH:MM' format.
    e.g., 6.5 -> '06:30'

    Inputs
    ▪ time: the numerical representation of time.

    Outputs
    ▪ time_str: the time in the 'HH:MM' format.

    Information about input and output types
    ▪ time: float.
    ▪ time_str: str
    """
    if pd.isnull(time):
        time_str = None

    else:
        time_str = str(timedelta(hours=float(time))).rsplit(":", 1)[0]

    return time_str


def find_phase_std(measurement_inst: MeasurementInstance, xM_phase):
    """This function computes the standard deviation of the phase.

    Inputs
    ▪ XM_phase: The variable values at the moment of the circadian minimum.
    ▪ X_std: [Global variable] Random samples of the phase.

    Outputs
    ▪ phase_std: The standard deviation the phase.

    Information about input and output types
    ▪ XM_phase: numpy array. The type of each element is float.
    ▪ X_std: numpy array. The type of each element is float.
    ▪ phase_std: float.
    """
    global X_std

    # Generate samples from the multivariate normal distribution
    X = np.random.multivariate_normal(
        xM_phase[:, 0], np.dot(xM_phase[:, 1:4], xM_phase[:, 1:4].T), 10000
    )

    X_std = np.zeros(len(X))
    mean_phase = measurement_function(measurement_inst, xM_phase[:, 0])

    for i in range(len(X)):
        X_std[i] = measurement_function(measurement_inst, X[i, :])

        if X_std[i] > mean_phase + 12:
            X_std[i] -= 24
        elif X_std[i] < mean_phase - 12:
            X_std[i] += 24

    # Filter X_std values to be between -12 and 36
    X_std = X_std[(X_std >= -12) & (X_std <= 36)]
    phase_std = np.std(X_std)

    return phase_std


def find_phase_mean():
    """This function computes the mean phase.

    Inputs
    ▪ X_std: [Global variable] Random samples of the phase.

    Outputs
    ▪ phase_mean: the mean phase

    Information about input and output types
    ▪ X_std: numpy array. The type of each element is float.
    ▪ phase_mean: float.
    """
    global X_std

    phase_mean = np.mean(X_std) + 1

    return phase_mean


def LSKF_circadian(dmy_hr, Thr, Tsteps, ALSMoutputs, bin_size):
    """The main function to implement the nonlinear state estimation of the circadian phase using the LSKF method.

    Inputs
    ▪ dmy_hr: The date on which we applied the ALSM algorithm to analyze the heart rate data.
    ▪ Thr: The heart rate data.
    ▪ Tsteps: The step data.
    ▪ ALSMoutputs: The output of the ALSM algorithm.
    ▪ bin_size: The bin size represents the duration for grouping the wearable data.

    Outputs
    ▪ LSKFoutputs: The estimates of the circadian phase.

    Information about input and output types
    ▪ dmy_hr: numpy array. The type of each element is float.
    ▪ Thr: numpy array. The type of each element is float.
    ▪ Tsteps: The type of each element is float.
    ▪ ALSMoutputs: The pandas Dataframe.
    ▪ bin_size: integer.
    ▪ LSKFoutputs: The pandas Dataframe.
    """
    # global subject_ID
    global model_phase_est, model_phase_std, fun, X_std, phase_est, phase_std

    # subject_ID = ID

    LSKFoutputs = []

    # Set up, Import Heart Rate phase est & std
    # k_noise = 1e-3 * np.diag([1, 1, 1])  # Smaller system noise
    k_noise = 6e-3 * np.diag([1, 1, 1])  # Smaller system noise
    # k_noise = 1e-2 * np.diag([1, 1, 1])  # Larger system noise

    raw_hr_data = Thr
    raw_steps_data = Tsteps
    stp_to_act = np.mean(Tsteps[:, 1])

    hr_phase_est, hr_phase_std = import_hr_phase(
        ALSMoutputs
    )  # Phase estimation from HR for each day
    num_days = len(hr_phase_est)

    # Define initial conditions
    # x_init = np.array([1, 0, 0.5])
    x_init = np.array(
        [-0.61, -0.76, 0.35]
    )  # choose a more reasonable initial condition.

    covariance_init = np.diag([0.01, 0.01, 0.01])
    M_init = np.linalg.cholesky(covariance_init)
    dim = len(covariance_init)

    model_phase_est = []
    model_phase_std = []

    phase_est = np.zeros(num_days)
    phase_std = np.zeros(num_days)

    raw_model_phase_est = np.zeros(num_days)
    raw_model_phase_std = np.zeros(num_days)
    make_fun_raw = [True, False]

    raw_model_x_init = x_init.copy()
    raw_model_M_init = M_init.copy()

    # Iterate for each day
    for i in range(num_days):
        # Bin data
        _, steps_data = bin_data(raw_hr_data, raw_steps_data, bin_size, i)

        # Get the date information for a given day
        python_datetime = (
            datetime.fromordinal(int(dmy_hr[i + 1]))
            + timedelta(days=np.float64(float(dmy_hr[i + 1]) % 1))
            - timedelta(days=366)
        )

        # If there is no steps data, make covariance matrix for the next day bigger
        # if steps_data is None:
        if len(steps_data) == 0:
            phase_est[i] = None
            phase_std[i] = None
            model_phase_est.append(None)
            model_phase_std.append(None)
            raw_model_phase_est[i] = None
            raw_model_phase_std[i] = None
            raw_model_measurement_inst = None
            measurement_inst = None

            covar = 2 * np.dot(M_init, np.transpose(M_init))
            M_init = np.linalg.cholesky(covar)

            # Modify HR phase estimate for saving output
            # hr_phase_est[i] = hr_phase_est[i]+24 if hr_phase_est[i] < 0 else hr_phase_est[i]
            hr_phase_est[i] = np.mod(hr_phase_est[i], 24)

            # Store results
            LSKFoutputs.append(
                [
                    python_datetime,
                    None,
                    None,
                    datestr(hr_phase_est[i]),
                    hr_phase_std[i],
                    datestr(model_phase_est[i]),
                    model_phase_std[i],
                    datestr(raw_model_phase_est[i]),
                    raw_model_phase_std[i],
                ]
            )

        # Otherwise, propagate the system foward
        else:
            steps = steps_data[:, 1]
            light = convert_steps_to_light(steps, stp_to_act)
            time_interval = np.arange(i * 24 * 60, (i + 1) * 24 * 60 + 1, 1) / 60
            k_observe = hr_phase_std[i] ** 2
            make_fun = [True, False]

            # Compute raw model output for comparison with LSKF output
            raw_model_time_inst = TimeUpdateInstance.define_instance(
                k_noise,
                dim,
                time_interval,
                light,
                raw_model_x_init,
                raw_model_M_init,
                make_fun_raw,
            )

            if i == 0 or pd.isnull(raw_model_measurement_inst):
                old_measurement_fun_model = None
            else:
                old_measurement_fun_model = raw_model_measurement_inst.measurement_fun

            raw_model_measurement_inst = MeasurementInstance.define(
                None, time_interval, None, old_measurement_fun_model
            )

            t_phase, raw_xM_phase, raw_xM_init, raw_model_measurement_inst = (
                raw_model_output(raw_model_time_inst, raw_model_measurement_inst)
            )
            raw_model_phase_est[i] = t_phase
            raw_model_phase_std[i] = find_phase_std(
                raw_model_measurement_inst, raw_xM_phase
            )
            raw_model_x_init = raw_xM_init[:, 0]
            raw_model_M_init = raw_xM_init[:, 1:4]

            # Shift HR Phase based on raw model prediction
            hr_phase_est[i] = modify_hr_phase(hr_phase_est[i], t_phase)

            # Initialize time update & measurement update inst for LSKF
            time_instance = TimeUpdateInstance.define_instance(
                k_noise, dim, time_interval, light, x_init, M_init, make_fun
            )

            if i == 0 or pd.isnull(measurement_inst):
                old_measurement_fun = None
            else:
                old_measurement_fun = measurement_inst.measurement_fun

            measurement_inst = MeasurementInstance.define(
                k_observe, time_interval, hr_phase_est[i], old_measurement_fun
            )

            # Implement the Level Set Kalman Filter
            xM_phase, xM_init, measurement_inst = lskf(time_instance, measurement_inst)

            # Save output, setup for subsequent iteration
            x_init = xM_init[:, 0]
            M_init = xM_init[:, 1:4]

            # Compute the phase estimation and error
            if pd.isnull(k_observe) or pd.isnull(hr_phase_est[i]):
                phase_std[i] = model_phase_std[i]
                phase_est[i] = model_phase_est[i]
            else:
                phase_std[i] = find_phase_std(measurement_inst, xM_phase)
                phase_est[i] = find_phase_mean()

            # Store results
            try:
                # Modify HR phase estimate for saving output
                # hr_phase_est[i] = hr_phase_est[i]+24 if hr_phase_est[i] < 0 else hr_phase_est[i]
                hr_phase_est[i] = np.mod(hr_phase_est[i], 24)

                # Save output
                LSKFoutputs.append(
                    [
                        python_datetime,
                        datestr(phase_est[i]),
                        phase_std[i],
                        datestr(hr_phase_est[i]),
                        hr_phase_std[i],
                        datestr(model_phase_est[i]),
                        model_phase_std[i],
                        datestr(raw_model_phase_est[i]),
                        raw_model_phase_std[i],
                    ]
                )

            except:
                LSKFoutputs.append(
                    [
                        python_datetime,
                        datestr(phase_est[i]),
                        phase_std[i],
                        None,
                        None,
                        datestr(model_phase_est[i]),
                        model_phase_std[i],
                        datestr(raw_model_phase_est[i]),
                        raw_model_phase_std[i],
                    ]
                )

    LSKFoutputs = np.array(LSKFoutputs)
    LSKFcolumns = [
        "date",
        "weighted_phase_estimate",
        "weighted_error",
        "heart_rate_phase_estimate",
        "heart_rate_phase_error",
        "unweighted_phase_estimate",
        "unweighted_phase_error",
        "raw_model_phase_estimate",
        "raw_model_phase_error",
    ]

    LSKFoutputs = pd.DataFrame(LSKFoutputs, columns=LSKFcolumns)

    return LSKFoutputs
