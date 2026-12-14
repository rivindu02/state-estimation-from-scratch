"""EKF, UKF, particle filter and multi-hypothesis EKF for 2D robot localization, in plain NumPy."""
from .ekf import EKF
from .mhekf import MultiEKF
from .pf import ParticleFilter
from .ukf import UKF

FILTERS = {"EKF": EKF, "UKF": UKF, "PF": ParticleFilter, "MHEKF": MultiEKF}
