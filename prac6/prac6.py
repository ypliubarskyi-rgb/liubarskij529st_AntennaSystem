import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv
from scipy.signal import find_peaks

lam = 0.026
D = 0.5
f = 0.2

k = 2.0 * np.pi / lam
R0 = D / 2.0
p = 2.0 * f
v = 3.5 * (R0 / p)


def safe_j1_over_u(u):
    out = np.empty_like(u, dtype=float)
    mask = np.abs(u) < 1e-9
    out[mask] = 0.5
    um = u[~mask]
    out[~mask] = jv(1, um) / um
    return out


def cross_term(u, v):
    v15 = 1.5 * v
    num = u * jv(1, u) * jv(2, v15) - v15 * jv(1, v15) * jv(2, u)
    den = v15**2 - u**2
    out = np.empty_like(u, dtype=float)
    mask = np.abs(den) < 1e-12
    out[mask] = 0.0
    out[~mask] = num[~mask] / den[~mask]
    return out


def main_term(u, v):
    num = v * jv(1, v) * jv(0, u) - u * jv(1, u) * jv(0, v)
    den = v**2 - u**2
    out = np.empty_like(u, dtype=float)
    mask = np.abs(den) < 1e-12
    out[mask] = 0.5 * (jv(1, v)**2 - jv(0, v) * jv(2, v))
    out[~mask] = num[~mask] / den[~mask]
    return out


def dn_raw_and_norm(theta_deg):
    theta = np.radians(theta_deg)
    u = k * R0 * np.sin(theta)
    cos2 = np.cos(theta / 2.0)**2
    common = 0.74 * main_term(u, v) + 0.26 * safe_j1_over_u(u)
    factor = 0.25 * cross_term(u, v) * (0.74 * jv(1, v) / v + 0.13)

    fh_signed = cos2 * (common - factor)
    fe_signed = cos2 * (common + factor)

    fh_abs = np.abs(fh_signed)
    fe_abs = np.abs(fe_signed)

    return (
        fh_abs / np.max(fh_abs),
        fe_abs / np.max(fe_abs),
        fh_signed / np.max(fh_abs),
        fe_signed / np.max(fe_abs),
    )


def find_level_0707_angles(theta_arr, f_arr, level=0.707):
    max_idx = int(np.argmax(f_arr))

    th_left = theta_arr[max_idx]
    for i in range(max_idx, 0, -1):
        if (f_arr[i] - level) * (f_arr[i - 1] - level) <= 0:
            if f_arr[i] != f_arr[i - 1]:
                th_left = theta_arr[i - 1] + (level - f_arr[i - 1]) * (theta_arr[i] - theta_arr[i - 1]) / (f_arr[i] - f_arr[i - 1])
            else:
                th_left = theta_arr[i - 1]
            break

    th_right = theta_arr[max_idx]
    for i in range(max_idx, len(f_arr) - 1):
        if (f_arr[i] - level) * (f_arr[i + 1] - level) <= 0:
            if f_arr[i + 1] != f_arr[i]:
                th_right = theta_arr[i] + (level - f_arr[i]) * (theta_arr[i + 1] - theta_arr[i]) / (f_arr[i + 1] - f_arr[i])
            else:
                th_right = theta_arr[i + 1]
            break

    return th_left, th_right


def find_all_zeros(theta_arr, f_signed, th_0707_l, th_0707_r):
    zeros = []
    for i in range(len(theta_arr) - 1):
        if f_signed[i] == 0.0 or (f_signed[i] * f_signed[i + 1] < 0):
            if f_signed[i + 1] != f_signed[i]:
                th_z = theta_arr[i] - f_signed[i] * (theta_arr[i + 1] - theta_arr[i]) / (f_signed[i + 1] - f_signed[i])
            else:
                th_z = theta_arr[i]
            if not (th_0707_l <= th_z <= th_0707_r):
                zeros.append(th_z)
    return np.array(zeros)


theta_deg = np.linspace(-90.0, 90.0, 36001)
fh_norm, fe_norm, fh_signed, fe_signed = dn_raw_and_norm(theta_deg)

max_idx_h = int(np.argmax(fh_norm))
th_max0_h = theta_deg[max_idx_h]
val_max0_h = fh_norm[max_idx_h]

th_0707_l, th_0707_r = find_level_0707_angles(theta_deg, fh_norm, 0.707)
width_0707 = th_0707_r - th_0707_l

zeros_h = find_all_zeros(theta_deg, fh_signed, th_0707_l, th_0707_r)

peaks_h, _ = find_peaks(fh_norm)
sl_idx_h = [i for i in peaks_h if not (th_0707_l <= theta_deg[i] <= th_0707_r)]
sl_ang_h = theta_deg[sl_idx_h]
sl_lvl_h = fh_norm[sl_idx_h]

print(f"k = {k:.2f} рад/м, R0 = {R0:.3f} м, p = {p:.2f} м, v = {v:.4f}")
print(f"theta_max0 = {th_max0_h:.2f} град, 2*theta_0.5 = {width_0707:.2f} град ({th_0707_l:.2f} .. {th_0707_r:.2f})")
print("Нули (град):", np.round(zeros_h[zeros_h >= 0], 2)[:6])
print("БЛ (град, уровень):", [(round(float(a), 2), round(float(l), 4)) for a, l in zip(sl_ang_h, sl_lvl_h) if a >= 0][:6])

plt.figure(figsize=(11, 6))
plt.plot(theta_deg, fh_norm, color="blue", linewidth=1.8, label="Площина H (|F_H(θ)|)")
plt.plot(theta_deg, fe_norm, color="red", linestyle="--", linewidth=1.6, label="Площина E (|F_E(θ)|)")
plt.axhline(0.707, color="green", linestyle=":", linewidth=1.5, label="Рівень 0.707")

plt.scatter([th_max0_h], [val_max0_h], color="navy", s=55, zorder=6, label=f"Головний макс. (θ_max0 = {th_max0_h:.2f}°)")
plt.scatter([th_0707_l, th_0707_r], [0.707, 0.707], color="green", s=45, zorder=6, label=f"Рівень 0.707 (2θ_0.5 ≈ {width_0707:.2f}°)")
plt.scatter(zeros_h, np.zeros_like(zeros_h), color="black", s=40, zorder=6, label="Нулі випромінювання")
plt.scatter(sl_ang_h, sl_lvl_h, color="darkorange", s=45, zorder=6, label="Максимуми бічних пелюсток")

plt.xlim(-90, 90)
plt.ylim(-0.02, 1.08)
plt.xlabel("Кут θ, град")
plt.ylabel("Нормована напруженість поля F(θ)")
plt.title("Нормовані ДС дзеркальної антени (Варіант 7: λ = 2.6 см, D = 0.5 м, f = 0.2 м)")
plt.grid(True)
plt.legend(loc="upper left")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7.5, 7.5))
ax = plt.subplot(111, polar=True)
th_rad = np.radians(theta_deg)

ax.plot(th_rad, fh_norm, color="blue", linewidth=1.8, label="Площина H (|F_H(θ)|)")
ax.plot(th_rad, fe_norm, color="red", linestyle="--", linewidth=1.6, label="Площина E (|F_E(θ)|)")

ax.scatter(np.radians([th_max0_h]), [val_max0_h], color="navy", s=55, zorder=6, label="Головний макс.")
ax.scatter(np.radians([th_0707_l, th_0707_r]), [0.707, 0.707], color="green", s=45, zorder=6, label="Рівень 0.707")
ax.scatter(np.radians(zeros_h), np.zeros_like(zeros_h), color="black", s=40, zorder=6, label="Нулі випромінювання")
ax.scatter(np.radians(sl_ang_h), sl_lvl_h, color="darkorange", s=45, zorder=6, label="Максимуми бічних пелюсток")

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_thetamin(-90)
ax.set_thetamax(90)
ax.set_rlim(0, 1.08)
ax.set_title("ДС дзеркальної антени у полярних координатах (Варіант 7)", pad=22)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2)
plt.tight_layout()
plt.show()