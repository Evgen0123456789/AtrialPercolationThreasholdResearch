import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.analitics_solutions import Grid
from WallThicknessTools.LaplasSolver import solve_laplace_interior
from WallThicknessTools.PairedDEMethod import compute_wall_thickness_interior

def run_test(form: str, num_trials: int = 5):
    print(f"\n=== Тестирование геометрии: {form} ===")
    
    shape = (256, 256, 256)
    spacing = (0.5, 0.5, 0.5)
    origin = (-64.0, -64.0, -64.0)
    
    errors = []
    
    for trial in range(num_trials):
        if form == "thick_sphere":
            r2 = np.random.uniform(15.0, 25.0)
            R1 = r2 + np.random.uniform(15.0, 25.0)
            grid = Grid(form=form, shape=shape, spacing=spacing, origin=origin, r2=r2, R1=R1)
            
        elif form == "cylinder":
            r2 = np.random.uniform(15.0, 25.0)
            R1 = r2 + np.random.uniform(10.0, 20.0)
            axis = np.random.randn(3)
            grid = Grid(form=form, shape=shape, spacing=spacing, origin=origin, r2=r2, R1=R1, axis=axis)
            
        elif form == "thick_plane":
            D = np.random.uniform(15.0, 25.0)
            n = np.random.randn(3)
            grid = Grid(form=form, shape=shape, spacing=spacing, origin=origin, D=D, normal=n)
            
        elif form == "dihedral_angle":
            alpha = np.random.uniform(np.pi/6, 5*np.pi/6)
            n1 = np.random.randn(3)
            n1 = n1 / np.linalg.norm(n1)
            v = np.random.randn(3)
            v = v - np.sum(v * n1) * n1
            v = v / np.linalg.norm(v)
            n2 = np.cos(alpha) * n1 + np.sin(alpha) * v
            
            grid = Grid(form=form, shape=shape, spacing=spacing, origin=origin, alpha=alpha, n1=n1, n2=n2)
        else:
            raise ValueError(f"Неизвестная форма: {form}")
            
        u_field = np.zeros(grid.shape, dtype=np.float64)
        u_field[grid.boundary1_mask] = 100.0
        u_field[grid.wall_mask] = 200
        u_field[grid.boundary2_mask] = 300.0
        
        interior_mask = grid.wall_mask & ~grid.boundary1_mask & ~grid.boundary2_mask
        interior_indices = np.argwhere(interior_mask)
        
        if len(interior_indices) < 100:
            continue
            
        u_field, grad_field, _ = solve_laplace_interior(
            u_field, interior_indices, spacing, max_iter=5000, tol=1e-5
        )
        
        surf1_indices = np.argwhere(grid.boundary1_mask)
        surf2_indices = np.argwhere(grid.boundary2_mask)
        
        awt_field, _ = compute_wall_thickness_interior(
            grad_field, interior_indices, surf1_indices, surf2_indices, spacing
        )
        
        empirical_thickness = awt_field[grid.wall_mask]
        theoretical_thickness = grid.true_power_lines_length[grid.wall_mask]
        
        valid_mask = (theoretical_thickness > 0) & (empirical_thickness > 0)
        if np.count_nonzero(valid_mask) < 100:
            continue
            
        emp_valid = empirical_thickness[valid_mask]
        theo_valid = theoretical_thickness[valid_mask]
        
        diff = emp_valid - theo_valid
        mean_diff = np.mean(diff)
        std_diff = np.std(diff)
        rel_error = np.mean(np.abs(diff) / theo_valid) * 100
        
        errors.append({'mean_diff': mean_diff, 'std_diff': std_diff, 'rel_error': rel_error})

    if errors:
        mean_std = np.mean([e['std_diff'] for e in errors])
        mean_rel_error = np.mean([e['rel_error'] for e in errors])
        print(f"Средний STD ошибки: {mean_std:.3f}")
        print(f"Средняя относительная ошибка: {mean_rel_error:.2f}%")
        
        if mean_std < 1.0 and mean_rel_error < 5.0:
            print("✅ Тест ПРОЙДЕН")
        else:
            print("⚠️ Тест ВЫЗЫВАЕТ СОМНЕНИЯ")

if __name__ == "__main__":
    print("Запуск аналитических тестов толщины...")
    run_test("thick_sphere", num_trials=3)
    run_test("cylinder", num_trials=3)
    run_test("thick_plane", num_trials=3)
    run_test("dihedral_angle", num_trials=3)
