import numpy as np
import dataclasses
from typing import Tuple
from scipy.ndimage import binary_dilation

@dataclasses.dataclass
class Grid:
    form: str
    shape: Tuple[int, int, int]
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(3))
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    
    r2: float = 20.0
    R1: float = 40.0
    D: float = 20.0
    alpha: float = np.pi / 4
    normal: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    axis: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    n1: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    n2: np.ndarray = dataclasses.field(default_factory=lambda: np.array([np.sin(np.pi/4), np.cos(np.pi/4), 0.0]))
    D1: float = 0.0
    D2: float = 0.0

    field: np.ndarray = dataclasses.field(init=False)
    wall_mask: np.ndarray = dataclasses.field(init=False)
    boundary1_mask: np.ndarray = dataclasses.field(init=False)
    boundary2_mask: np.ndarray = dataclasses.field(init=False)
    
    true_power_lines_length: np.ndarray = dataclasses.field(init=False)
    calc_power_lines_length: np.ndarray = dataclasses.field(init=False)

    def __post_init__(self):
        self.direction = np.asarray(self.direction, dtype=np.float64)
        if self.direction.shape != (3, 3):
            raise ValueError("direction must be a 3x3 matrix")
        norms = np.linalg.norm(self.direction, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("direction rows must be non-zero")
        self.direction = self.direction / norms

        self.spacing = tuple(float(s) for s in self.spacing)
        self.origin = tuple(float(o) for o in self.origin)
        self.shape = tuple(int(s) for s in self.shape)

        self.field = np.zeros(self.shape, dtype=np.bool_)
        self.wall_mask = np.zeros(self.shape, dtype=np.bool_)
        self.boundary1_mask = np.zeros(self.shape, dtype=np.bool_)
        self.boundary2_mask = np.zeros(self.shape, dtype=np.bool_)
        
        self.true_power_lines_length = np.zeros(self.shape, dtype=np.float64)
        self.calc_power_lines_length = np.zeros(self.shape, dtype=np.float64)

        if self.form == "thick_sphere":
            self._make_thick_sphere()
        elif self.form == "cylinder":
            self._make_cylinder()
        elif self.form == "thick_plane":
            self._make_thick_plane()
        elif self.form == "dihedral_angle":
            self._make_dihedral_angle()
        else:
            raise ValueError(f"Wrong type of solution: {self.form!r}")

    def _world_coords(self) -> np.ndarray:
        nx, ny, nz = self.shape
        sx, sy, sz = self.spacing
        i = np.arange(nx) * sx
        j = np.arange(ny) * sy
        k = np.arange(nz) * sz
        I, J, K = np.meshgrid(i, j, k, indexing="ij")
        local = np.stack([I, J, K], axis=-1)
        world = local @ self.direction
        world += np.asarray(self.origin, dtype=np.float64)
        return world

    def _apply_dilation_and_intersect(self, outer_mask: np.ndarray, inner_mask: np.ndarray, K: int = 2):
        dilated_wall = binary_dilation(self.wall_mask, iterations=K)
        self.boundary1_mask = dilated_wall & outer_mask
        self.boundary2_mask = dilated_wall & inner_mask

    def _make_thick_sphere(self):
        world = self._world_coords()
        r = np.linalg.norm(world, axis=-1)
        
        self.wall_mask = (r >= self.r2) & (r <= self.R1)
        self.field = self.wall_mask.copy()
        
        thickness = np.where(self.wall_mask, float(self.R1 - self.r2), 0.0)
        self.true_power_lines_length = thickness
        self.calc_power_lines_length = thickness.copy()
        
        self._apply_dilation_and_intersect(outer_mask=(r > self.R1), inner_mask=(r < self.r2))

    def _make_cylinder(self):
        world = self._world_coords()
        axis = self.axis / np.linalg.norm(self.axis)
        
        proj = np.sum(world * axis, axis=-1, keepdims=True)
        perp = world - proj * axis
        r = np.linalg.norm(perp, axis=-1)
        
        self.wall_mask = (r >= self.r2) & (r <= self.R1)
        self.field = self.wall_mask.copy()
        
        thickness = np.where(self.wall_mask, float(self.R1 - self.r2), 0.0)
        self.true_power_lines_length = thickness
        self.calc_power_lines_length = thickness.copy()
        
        self._apply_dilation_and_intersect(outer_mask=(r > self.R1), inner_mask=(r < self.r2))

    def _make_thick_plane(self):
        world = self._world_coords()
        n = self.normal / np.linalg.norm(self.normal)
        d = world @ n
        
        self.wall_mask = (d >= -self.D) & (d <= self.D)
        self.field = self.wall_mask.copy()
        
        thickness = np.where(self.wall_mask, float(2 * self.D), 0.0)
        self.true_power_lines_length = thickness
        self.calc_power_lines_length = thickness.copy()
        
        self._apply_dilation_and_intersect(outer_mask=(d > self.D), inner_mask=(d < -self.D))

    def _make_dihedral_angle(self):
        world = self._world_coords()
        n1 = self.n1 / np.linalg.norm(self.n1)
        n2 = self.n2 / np.linalg.norm(self.n2)
        
        d1_raw = world @ n1
        d2_raw = world @ n2
        
        d1 = self.D1 - d1_raw
        d2 = self.D2 - d2_raw
        
        self.wall_mask = (d1 >= 0) & (d2 >= 0)
        self.field = self.wall_mask.copy()
        
        self._apply_dilation_and_intersect(outer_mask=(d1 < 0) & (d2 >= 0), inner_mask=(d1 >= 0) & (d2 < 0))
        
        alpha = np.arccos(np.clip(np.sum(n1 * n2), -1.0, 1.0))
        sin_alpha = np.sin(alpha)
        cos_alpha = np.cos(alpha)
        
        sin_alpha_safe = np.maximum(sin_alpha, 1e-6)
        R_sq = (d1**2 + d2**2 - 2 * d1 * d2 * cos_alpha) / (sin_alpha_safe**2)
        R = np.sqrt(np.maximum(R_sq, 0.0))
        
        thickness = np.where(self.wall_mask, R * alpha, 0.0)
        self.true_power_lines_length = thickness
        self.calc_power_lines_length = thickness.copy()
