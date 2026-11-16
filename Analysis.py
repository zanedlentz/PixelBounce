import autofit as af
import numpy as np
class Analysis(af.Analysis):
    def __init__(self,signal_level, data: np.ndarray, noise_map: np.ndarray):
        """
        The `Analysis` class acts as an interface between the data and model in **PyAutoFit**.

        Its `log_likelihood_function` defines how the model is fitted to the data and it is
        called many times by the non-linear search fitting algorithm.

        In this example the `Analysis` `__init__` constructor only contains the `data`
        and `noise-map`, but it can be easily extended to include other quantities.

        Parameters
        ----------
        data
            A 1D numpy array containing the data (e.g. a noisy 1D signal) fitted in the
            workspace examples.
        noise_map
            A 1D numpy array containing the noise values of the data, used for computing
            the goodness of fit metric, the log likelihood.
        """
        super().__init__()

        self.data = data
        self.noise_map = noise_map
        self.signal_level= signal_level

    def log_likelihood_function(self, instance):
        model_data = np.zeros_like(self.data)  # shape (8, N)

        try:
            for i in range(len(self.signal_level)):
                signal_levels = self.signal_level[i]
                model_row = instance.model_data_from(signal_levels)
                model_data[i, :] = model_row
        except Exception:
            return -1.0e99
            

        residual_map = self.data - model_data
        chi_squared_map = (residual_map / self.noise_map) ** 2.0
        chi_squared = np.sum(chi_squared_map)
        noise_norm = np.sum(np.log(2 * np.pi * self.noise_map ** 2.0))

        return -0.5 * (chi_squared + noise_norm)