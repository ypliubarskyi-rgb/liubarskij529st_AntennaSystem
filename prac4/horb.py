import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# Исходные данные по заданию (Вариант 7)
lam = 3.9      # длина волны, см
h = 16.0       # расстояние между стержнями двухстержневой ДСА, см
l = 23.7       # длина стержня, см
xi = 1.156     # коэффициент замедления по Рис. 4.7 (d_сер/(2*lam)=0.295, eps_r=2.2)

theta_deg = np.linspace(-90, 90, 7201)
theta_rad = np.radians(theta_deg)

# 1. Одностержневая ДСА: плоскости H и E (формулы 4.19-4.24)
psi = (np.pi * l / lam) * (xi - np.cos(theta_rad))
psi_safe = np.where(np.abs(psi) < 1e-12, 1e-12, psi)
F_H_raw = np.abs(np.sin(psi_safe) / psi_safe)
F_H = F_H_raw / np.max(F_H_raw)

F_E_raw = F_H_raw * np.cos(theta_rad)
F_E = np.abs(F_E_raw) / np.max(np.abs(F_E_raw))

# 2. Двухстержневая ДСА (h = 16 см): плоскости H и E
F_arr = np.abs(np.cos((np.pi * h / lam) * np.sin(theta_rad)))
F_2H_raw = F_H_raw * F_arr
F_2H = F_2H_raw / np.max(F_2H_raw)

F_2E_raw = np.abs(F_E_raw) * F_arr
F_2E = F_2E_raw / np.max(F_2E_raw)

def get_curve_points(th_deg, y_vals):
    """Возвращает углы и точные значения кривой для нулей, первых 3 БП и уровня 0.707."""
    # Нули (локальные минимумы, близкие к 0)
    min_idx, _ = find_peaks(-y_vals, prominence=0.02)
    zero_idx = min_idx[y_vals[min_idx] < 0.03]

    # Первые 3 максимума боковых лепестков (исключая главный максимум)
    peaks_idx, _ = find_peaks(y_vals, prominence=0.01)
    main_idx = np.argmax(y_vals)
    side_idx = [i for i in peaks_idx if i != main_idx]
    # Сортируем по убыванию амплитуды и берём 3 наибольших боковых лепестка
    side_idx = sorted(side_idx, key=lambda i: y_vals[i], reverse=True)[:3]
    side_idx = sorted(side_idx)

    # Точки пересечения с уровнем 0.707 в районе главного лепестка
    pos_mask = (th_deg >= 0) & (th_deg <= 45)
    pos_indices = np.where(pos_mask)[0]
    i_r = pos_indices[np.argmin(np.abs(y_vals[pos_indices] - 0.707))]

    neg_mask = (th_deg <= 0) & (th_deg >= -45)
    neg_indices = np.where(neg_mask)[0]
    i_l = neg_indices[np.argmin(np.abs(y_vals[neg_indices] - 0.707))]

    return {
        'z_th': th_deg[zero_idx], 'z_y': y_vals[zero_idx],
        'm_th': th_deg[side_idx], 'm_y': y_vals[side_idx],
        'p707_th': np.array([th_deg[i_l], th_deg[i_r]]),
        'p707_y': np.array([y_vals[i_l], y_vals[i_r]]),
        'width_0707': th_deg[i_r] - th_deg[i_l]
    }

pts_H = get_curve_points(theta_deg, F_H)
pts_E = get_curve_points(theta_deg, F_E)
pts_2H = get_curve_points(theta_deg, F_2H)
pts_2E = get_curve_points(theta_deg, F_2E)

# --- ГРАФИК 1: Одностержневая ДСА (декартова СК) ---
plt.figure(figsize=(10, 6))
plt.plot(theta_deg, F_H, label='Площина H ($|F_H(\\theta)|$)', color='blue', linewidth=2)
plt.plot(theta_deg, F_E, label='Площина E ($|F_E(\\theta)|$)', color='red', linestyle='--', linewidth=2)
plt.axhline(0.707, color='green', linestyle=':', linewidth=1.5, label='Рівень 0.707')

plt.scatter(pts_H['z_th'], pts_H['z_y'], color='black', marker='o', s=45, zorder=5, label='Нулі')
plt.scatter(pts_H['m_th'], pts_H['m_y'], color='blue', marker='o', s=45, zorder=5, label='Максимуми БП (H)')
plt.scatter(pts_E['m_th'], pts_E['m_y'], color='red', marker='o', s=45, zorder=5, label='Максимуми БП (E)')
plt.scatter(pts_H['p707_th'], pts_H['p707_y'], color='green', marker='o', s=50, zorder=6,
            label=f"Рівень 0.707 H ($2\\theta_{{0.707}} \\approx {pts_H['width_0707']:.1f}^\\circ$)")
plt.scatter(pts_E['p707_th'], pts_E['p707_y'], color='orange', marker='o', s=50, zorder=6,
            label=f"Рівень 0.707 E ($2\\theta_{{0.707}} \\approx {pts_E['width_0707']:.1f}^\\circ$)")

plt.title('Одностержнева ДСА, лінійна СК (Варіант 7: $\\lambda=3.9$ см, $l=23.7$ см, $\\xi=1.156$)')
plt.xlabel('Кут $\\theta$, град')
plt.ylabel('Нормована ДС $F(\\theta)$')
plt.xlim(-90, 90)
plt.ylim(-0.02, 1.05)
plt.grid(True)
plt.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.savefig('cartesian1.png', dpi=300)

# --- ГРАФИК 2: Одностержневая ДСА (полярна СК) ---
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='polar')
ax.plot(theta_rad, F_H, label='Площина H', color='blue', linewidth=2)
ax.plot(theta_rad, F_E, label='Площина E', color='red', linestyle='--', linewidth=2)
ax.plot(theta_rad, np.full_like(theta_rad, 0.707), color='green', linestyle=':', linewidth=1.5, label='Рівень 0.707')

ax.scatter(np.radians(pts_H['z_th']), pts_H['z_y'], color='black', marker='o', s=45, zorder=5, label='Нулі')
ax.scatter(np.radians(pts_H['m_th']), pts_H['m_y'], color='blue', marker='o', s=45, zorder=5, label='Максимуми БП (H)')
ax.scatter(np.radians(pts_E['m_th']), pts_E['m_y'], color='red', marker='o', s=45, zorder=5, label='Максимуми БП (E)')
ax.scatter(np.radians(pts_H['p707_th']), pts_H['p707_y'], color='green', marker='o', s=50, zorder=6, label='Рівень 0.707 (H)')
ax.scatter(np.radians(pts_E['p707_th']), pts_E['p707_y'], color='orange', marker='o', s=50, zorder=6, label='Рівень 0.707 (E)')

ax.set_theta_zero_location('N')
ax.set_theta_direction(-1)
ax.set_thetamin(-90)
ax.set_thetamax(90)
ax.set_ylim(0, 1.05)
ax.set_title('Одностержнева ДСА, полярна СК (Варіант 7)', va='bottom')
ax.legend(loc='lower left', fontsize=8)
plt.tight_layout()
plt.savefig('1_polar.png', dpi=300)

# --- ГРАФИК 3: Двухстержневая ДСА (декартова СК, h = 16 см) ---
plt.figure(figsize=(10, 6))
plt.plot(theta_deg, F_2H, label='Двостержнева ДСА — площина H ($h=16$ см)', color='purple', linewidth=2)
plt.plot(theta_deg, F_2E, label='Двостержнева ДСА — площина E ($h=16$ см)', color='brown', linestyle='--', linewidth=2)
plt.axhline(0.707, color='green', linestyle=':', linewidth=1.5, label='Рівень 0.707')

plt.scatter(pts_2H['z_th'], pts_2H['z_y'], color='black', marker='o', s=45, zorder=5, label='Нулі')
plt.scatter(pts_2H['m_th'], pts_2H['m_y'], color='purple', marker='o', s=45, zorder=5, label='Максимуми БП (H)')
plt.scatter(pts_2E['m_th'], pts_2E['m_y'], color='brown', marker='o', s=45, zorder=5, label='Максимуми БП (E)')
plt.scatter(pts_2H['p707_th'], pts_2H['p707_y'], color='green', marker='o', s=50, zorder=6,
            label=f"Рівень 0.707 H ($2\\theta_{{0.707}} \\approx {pts_2H['width_0707']:.1f}^\\circ$)")

plt.title('Двостержнева ДСА, лінійна СК (Варіант 7: $\\lambda=3.9$ см, $h=16$ см)')
plt.xlabel('Кут $\\theta$, град')
plt.ylabel('Нормована ДС $F_2(\\theta)$')
plt.xlim(-90, 90)
plt.ylim(-0.02, 1.05)
plt.grid(True)
plt.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.savefig('2_polar.png', dpi=300)

# --- ГРАФИК 4: Двухстержневая ДСА (полярна СК, h = 16 см) ---
fig2 = plt.figure(figsize=(8, 8))
ax2 = fig2.add_subplot(111, projection='polar')
ax2.plot(theta_rad, F_2H, label='Площина H (2 стрижні)', color='purple', linewidth=2)
ax2.plot(theta_rad, F_2E, label='Площина E (2 стрижні)', color='brown', linestyle='--', linewidth=2)
ax2.plot(theta_rad, np.full_like(theta_rad, 0.707), color='green', linestyle=':', linewidth=1.5, label='Рівень 0.707')

ax2.scatter(np.radians(pts_2H['z_th']), pts_2H['z_y'], color='black', marker='o', s=45, zorder=5, label='Нулі')
ax2.scatter(np.radians(pts_2H['m_th']), pts_2H['m_y'], color='purple', marker='o', s=45, zorder=5, label='Максимуми БП (H)')
ax2.scatter(np.radians(pts_2E['m_th']), pts_2E['m_y'], color='brown', marker='o', s=45, zorder=5, label='Максимуми БП (E)')
ax2.scatter(np.radians(pts_2H['p707_th']), pts_2H['p707_y'], color='green', marker='o', s=50, zorder=6, label='Рівень 0.707 (H)')

ax2.set_theta_zero_location('N')
ax2.set_theta_direction(-1)
ax2.set_thetamin(-90)
ax2.set_thetamax(90)
ax2.set_ylim(0, 1.05)
ax2.set_title('Двостержнева ДСА, полярна СК (Варіант 7: $h=16$ см)', va='bottom')
ax2.legend(loc='lower left', fontsize=8)
plt.tight_layout()
plt.savefig('polar2.png', dpi=300)

plt.show()
