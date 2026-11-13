import numpy as np
import dataclasses


@dataclasses.dataclass
class Grid:
    form: str
    shape: tuple[float, float, float]
    origin: tuple[float, float, float] = (0, 0, 0)
    direction: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(3))
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Эти поля заполняются после построения сетки, поэтому init=False
    field: np.ndarray = dataclasses.field(init=False)
    true_power_lines_length: np.ndarray = dataclasses.field(init=False)
    calc_power_lines_length: np.ndarray = dataclasses.field(init=False)

    def __post_init__(self):
        # direction должен быть матрицей 3x3 (столбцы/строки — ортонормированный базис)
        self.direction = np.asarray(self.direction, dtype=np.float64)
        if self.direction.shape != (3, 3):
            raise ValueError("direction must be a 3x3 matrix")
        # нормируем строки на всякий случай
        norms = np.linalg.norm(self.direction, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("direction rows must be non-zero")
        self.direction = self.direction / norms

        self.spacing = tuple(float(s) for s in self.spacing)
        self.origin = tuple(float(o) for o in self.origin)
        self.shape = tuple(int(s) for s in self.shape)

        self.field = np.zeros(self.shape, dtype=np.bool_)
        self.true_power_lines_length = np.zeros(0, dtype=np.float64)
        self.calc_power_lines_length = np.zeros(0, dtype=np.float64)

        if self.form == "sphere":
            self._make_sphere()
        elif self.form == "layer":
            self._make_layer()
        elif self.form == "biface angle":
            self._make_angle()
        elif self.form == "conus":
            self._make_conus()
        else:
            raise ValueError(f"Wrong type of solution: {self.form!r}")

    # ------------------------------------------------------------------
    # Вспомогательное: мировые координаты центров вокселей
    # ------------------------------------------------------------------
    def _world_coords(self) -> np.ndarray:
        """
        Возвращает массив (Nx, Ny, Nz, 3) с мировыми координатами центров вокселей.
        Локальные индексы (i,j,k) -> origin + direction^T @ (i*sx, j*sy, k*sz).
        """
        nx, ny, nz = self.shape
        sx, sy, sz = self.spacing
        i = np.arange(nx) * sx
        j = np.arange(ny) * sy
        k = np.arange(nz) * sz
        I, J, K = np.meshgrid(i, j, k, indexing="ij")  # (nx, ny, nz)

        local = np.stack([I, J, K], axis=-1)           # (nx, ny, nz, 3)
        # direction: строки — оси локальной СК в мировых координатах
        world = local @ self.direction                  # (nx, ny, nz, 3)
        world += np.asarray(self.origin, dtype=np.float64)
        return world

    # ------------------------------------------------------------------
    # sphere: |P - center| <= R
    # ------------------------------------------------------------------
    def _make_sphere(self, R: float, center: tuple[float, float, float]):
        world = self._world_coords()
        c = np.asarray(center, dtype=np.float64)
        dist2 = np.sum((world - c) ** 2, axis=-1)
        self.field = dist2 <= R * R

    # ------------------------------------------------------------------
    # layer: |<(A,B,C),(x,y,z)>| <= T  (плоский слой толщиной 2T)
    # ------------------------------------------------------------------
    def _make_layer(self, A: float, B: float, C: float, T: float):
        n = np.array([A, B, C], dtype=np.float64)
        norm = np.linalg.norm(n)
        if norm == 0:
            raise ValueError("Layer normal vector must be non-zero")
        n /= norm
        world = self._world_coords()
        # (x,y,z) — мировые координаты; плоскость проходит через origin?
        # По формуле |<n, (x,y,z)>| <= T — плоскость через начало мировых координат.
        d = world @ n                                  # (nx, ny, nz)
        self.field = np.abs(d) <= T

    # ------------------------------------------------------------------
    # biface angle: пересечение двух полуплоскостей, заданных нормалями.
    # Угол задаётся двумя плоскостями через origin:
    #   <n1, P> >= 0  и  <n2, P> >= 0  (двугранный угол)
    # ------------------------------------------------------------------
    def _make_angle(self, A1, B1, C1, A2, B2, C2):
        n1 = np.array([A1, B1, C1], dtype=np.float64)
        n2 = np.array([A2, B2, C2], dtype=np.float64)
        for n in (n1, n2):
            if np.linalg.norm(n) == 0:
                raise ValueError("Angle normal vector must be non-zero")
        n1 /= np.linalg.norm(n1)
        n2 /= np.linalg.norm(n2)
        world = self._world_coords()
        d1 = world @ n1
        d2 = world @ n2
        self.field = (d1 >= 0) & (d2 >= 0)

    # ------------------------------------------------------------------
    # conus: направление (A,B,C) + раствор alpha (полуугол при вершине, рад)
    # Вершина — origin, ось — (A,B,C). Точка внутри, если
    #   <unit(P - apex), axis> >= cos(alpha)  и  <axis, P - apex> >= 0
    # ------------------------------------------------------------------
    def _make_conus(self, alpha: float, A: float, B: float, C: float):
        axis = np.array([A, B, C], dtype=np.float64)
        n = np.linalg.norm(axis)
        if n == 0:
            raise ValueError("Cone axis must be non-zero")
        axis /= n
        cos_a = np.cos(alpha)
        apex = np.asarray(self.origin, dtype=np.float64)

        world = self._world_coords()
        v = world - apex                                # (nx, ny, nz, 3)
        proj = v @ axis                                 # вдоль оси
        r = np.linalg.norm(v, axis=-1)

        # защита от деления на 0 в вершине
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_theta = np.where(r > 0, proj / r, 1.0)

        self.field = (proj >= 0) & (cos_theta >= cos_a)