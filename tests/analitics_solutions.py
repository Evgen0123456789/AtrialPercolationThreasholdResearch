import numpy as np
import dataclasses

@dataclasses
class Grid:
    form: str
    field: np.ndarray[np.bool_]
    origin: tuple[float, float, float] = (0, 0, 0)
    direction: np.ndarray = np.eye(3)  # Надо к tuple
    spacing: tuple[float, float, float]

    true_power_lines_length: np.ndarray[np.float64]
    calc_power_lines_length: np.ndarray[np.float64]

    def __init__(
            self,
            form: str,
            shape: tuple[float, float, float],
            origin: tuple[float, float, float],
            direction,
            spacing: tuple[float, float, float],
            *args,
            **kwargs):
        self.form = form
        self.field = np.zeros(shape=shape, dtype=np.bool_)
        if form == "sphere":
            self._make_sphere(*args, **kwargs)
        elif form == "layer":
            self._make_layer(*args, **kwargs)
        elif form == "biface angle":
            self._make_angle(*args, **kwargs)
        elif form == "conus":
            self._make_conus(*args, **kwargs)
        else:
            raise ValueError("Wrong type of solution!")

    def _make_sphere(self, R: float, center: tuple[float, float, float]):
        pass

    def _make_layer(self, A, B, C, T):
        pass  # |<(A,B,C),(x,y,z)>| <= T (или как это сделать?)

    def _make_angle(self, A1, B1, C1, A2, B2, C2):
        pass

    def _make_conus(self, alpha, A, B, C):  # направление + раствор
        pass