import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Button, Slider

N       = 120
L       = 8.0
V_MEAN  = 4.0          
MODE    = "real"       
V_MEAN_REAL = 1.5

m       = 1.0          
kB      = 1.0          
SIGMA   = 0.18
EPS     = 1.0          
RCUT    = 2.5 * SIGMA  
DT      = 0.0003        
DIM     = 2           
RAD_IDEAL = 0.05
IDEAL_MARKER_PX = 18.0

USE_SI = True
KB_SI    = 1.380649e-23
SIGMA_SI = 3.40e-10
EPS0_SI  = 120.0 * KB_SI
MASS_SI  = 39.95 * 1.66053907e-27
T_FACTOR = EPS0_SI / KB_SI
V_FACTOR = (SIGMA_SI/SIGMA) ** 2
P_FACTOR = EPS0_SI / ((SIGMA_SI/SIGMA) ** 2)

E_FACTOR = EPS0_SI
L_FACTOR = SIGMA_SI/SIGMA
VEL_FACTOR = np.sqrt(EPS0_SI / MASS_SI)

def conv_T(t):   return t * T_FACTOR if USE_SI else t
def conv_S(s):   return s * V_FACTOR if USE_SI else s
def conv_P(p):   return p * P_FACTOR if USE_SI else p
def conv_E(e):   return e * E_FACTOR if USE_SI else e
def conv_L(x):   return x * L_FACTOR if USE_SI else x
def conv_VEL(v): return v * VEL_FACTOR if USE_SI else v

def u_T():  return "К"   if USE_SI else "(LJ)"
def u_S():  return "м²"  if USE_SI else "(LJ)"
def u_P():  return "Па"  if USE_SI else "(LJ)"
def u_E():  return "Дж"  if USE_SI else "(LJ)"
def u_L():  return "м"   if USE_SI else "(LJ)"
def u_VEL():return "м/с" if USE_SI else "(LJ)"

PREFIXES = [
    (1e24, "Y"), (1e21, "Z"), (1e18, "E"), (1e15, "P"), (1e12, "T"),
    (1e9, "Г"), (1e6, "М"), (1e3, "к"), (1.0, ""),
    (1e-3, "м"), (1e-6, "мк"), (1e-9, "н"), (1e-12, "п"),
    (1e-15, "ф"), (1e-18, "а"), (1e-21, "з"), (1e-24, "и"),
]

def _pick_prefix(av):
    for scale, pref in PREFIXES:
        if av >= scale:
            return scale, pref
    return PREFIXES[-1]

def _fmt_num(x):
    ax = abs(x)
    if ax == 0:
        return "0"
    if ax >= 100:
        return f"{x:.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"

def fmt_si(value, conv, base_unit, area=False):
    """Форматирует число с метрической приставкой вместо записи 3.4e-10."""
    v = conv(value)
    if not USE_SI:
        return f"{v:.3f} {base_unit}"
    if v == 0:
        return f"0 {base_unit}"
    av = abs(v)
    if area:
        lin = np.sqrt(av)
        scale, pref = _pick_prefix(lin)
        num = v / (scale ** 2)
        return f"{_fmt_num(num)} {pref}{base_unit}"
    scale, pref = _pick_prefix(av)
    num = v / scale
    return f"{_fmt_num(num)} {pref}{base_unit}"

def make_tick_formatter(base_unit, area=False, ref_value=None):
    """FuncFormatter для оси: значения уже в СИ. Единая приставка по ref_value."""
    from matplotlib.ticker import FuncFormatter
    if not USE_SI:
        def _lj(v, pos):
            if v == 0:
                return "0"
            return f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}"
        _lj.unit = base_unit
        return FuncFormatter(_lj)
    if area:
        lin = np.sqrt(abs(ref_value)) if ref_value else 1.0
        scale, pref = _pick_prefix(lin)
        denom = scale ** 2
    else:
        scale, pref = _pick_prefix(abs(ref_value) if ref_value else 1.0)
        denom = scale
    unit = f"{pref}{base_unit}"
    def _f(v, pos):
        if v == 0:
            return "0"
        return f"{v/denom:.0f}" if abs(v/denom) >= 10 else f"{v/denom:.1f}"
    _f.unit = unit
    return FuncFormatter(_f)

def fmt_val(value, conv, unit):
    if conv is conv_S:
        return fmt_si(value, conv, "м²" if USE_SI else "(LJ)", area=True)
    if USE_SI:
        base = {id(conv_L): "м", id(conv_P): "Па", id(conv_E): "Дж",
                id(conv_VEL): "м/с", id(conv_T): "К"}.get(id(conv), unit)
    else:
        base = unit
    return fmt_si(value, conv, base, area=False)

def fmt(value, kind):
    if kind == "T": return fmt_si(value, conv_T, "К" if USE_SI else "(LJ)")
    if kind == "S": return fmt_si(value, conv_S, "м²" if USE_SI else "(LJ)", area=True)
    if kind == "P": return fmt_si(value, conv_P, "Па" if USE_SI else "(LJ)")
    return _fmt_num(value)

def lj_potential(r):
    sr6 = (SIGMA / r) ** 6
    return 4.0 * EPS * (sr6 * sr6 - sr6)

def compute_vdw_constants():
    b = 0.5 * np.pi * SIGMA ** 2
    r_min = 2.0 ** (1.0 / 6.0) * SIGMA
    r = np.linspace(r_min, RCUT, 20000)
    U = lj_potential(r)
    integrand = U * 2.0 * np.pi * r
    if hasattr(np, 'trapezoid'):
        a = -0.5 * np.trapezoid(integrand, r)
    else:
        a = -0.5 * np.trapz(integrand, r)
    return a, b

def update_vdw_constants():
    global A_VDW, B_VDW, V_C, T_C, P_C
    A_VDW, B_VDW = compute_vdw_constants()
    if A_VDW > 0.0 and B_VDW > 0.0:
        V_C = 2.0 * N * B_VDW
        T_C = 8.0 * A_VDW / (27.0 * B_VDW * kB)
        P_C = A_VDW / (27.0 * B_VDW ** 2)
    else:
        V_C = T_C = P_C = 0.0

A_VDW = B_VDW = V_C = T_C = P_C = 0.0
update_vdw_constants()

def maxwell_velocities(n, v_mean):
    sigma_v = v_mean / np.sqrt(np.pi / 2.0)
    vx = np.random.normal(0.0, sigma_v, n)
    vy = np.random.normal(0.0, sigma_v, n)
    return vx, vy

class GasSystem:
    def __init__(self):
        self.reset()

    def reset(self):
        global L, V_MEAN, V_MEAN_REAL
        cols = int(np.ceil(np.sqrt(N)))
        cell = (L - 0.6) / cols
        xs, ys = [], []
        for i in range(cols):
            for j in range(cols):
                if len(xs) >= N: break
                xs.append(0.3 + cell * (i + 0.5))
                ys.append(0.3 + cell * (j + 0.5))
        
        rad = RAD_IDEAL if MODE == "ideal" else SIGMA * 0.5
        self.x = np.clip(np.array(xs[:N]), rad, L - rad)
        self.y = np.clip(np.array(ys[:N]), rad, L - rad)

        if MODE == "ideal":
            ang = np.random.uniform(0, 2 * np.pi, N)
            self.vx = V_MEAN * np.cos(ang)
            self.vy = V_MEAN * np.sin(ang)
        else:
            self.vx, self.vy = maxwell_velocities(N, V_MEAN_REAL)

        self.fx = np.zeros(N)
        self.fy = np.zeros(N)
        self.flash = np.zeros(N)
        self.reset_measurements()

        if MODE == "real":
            self.compute_forces_lj()

        warm = 400
        for _ in range(warm):
            self.step()
        self.reset_measurements()

    def reset_measurements(self):
        self.wall_impulse = 0.0
        self.wall_hits = 0
        self.meas_time = 0.0


    def compute_forces_lj(self):
        self.fx[:] = 0.0
        self.fy[:] = 0.0
        rc2 = RCUT * RCUT
        dx = self.x[:, None] - self.x[None, :]
        dy = self.y[:, None] - self.y[None, :]
        r2 = dx * dx + dy * dy
        iu = np.triu_indices(N, k=1)
        dx, dy, r2 = dx[iu], dy[iu], r2[iu]
        mask = (r2 < rc2) & (r2 > 1e-7)
        dx, dy, r2 = dx[mask], dy[mask], r2[mask]
        if r2.size == 0: return 0.0

        inv2 = (SIGMA * SIGMA) / r2
        inv6 = inv2 ** 3
        inv12 = inv6 ** 2
        f_over_r = 24.0 * EPS * (2.0 * inv12 - inv6) / r2
        fx = f_over_r * dx
        fy = f_over_r * dy
        ii, jj = iu[0][mask], iu[1][mask]
        np.add.at(self.fx, ii, fx)
        np.add.at(self.fy, ii, fy)
        np.add.at(self.fx, jj, -fx)
        np.add.at(self.fy, jj, -fy)
        return np.sum(f_over_r * r2)

    def elastic_collisions(self):
        rad = RAD_IDEAL if MODE == "ideal" else SIGMA * 0.5
        d = 2.0 * rad
        d2 = d * d
        dx = self.x[:, None] - self.x[None, :]
        dy = self.y[:, None] - self.y[None, :]
        r2 = dx * dx + dy * dy
        iu = np.triu_indices(N, k=1)
        idx = np.where((r2[iu] < d2) & (r2[iu] > 1e-9))[0]
        
        
        for k in idx:
            i, j = iu[0][k], iu[1][k]
            rx, ry = self.x[i] - self.x[j], self.y[i] - self.y[j]
            r = np.hypot(rx, ry)
            if r < 1e-9: continue
            nx, ny = rx / r, ry / r
            dvx, dvy = self.vx[i] - self.vx[j], self.vy[i] - self.vy[j]
            vn = dvx * nx + dvy * ny
            if vn > 0: continue
            
            self.vx[i] -= vn * nx; self.vy[i] -= vn * ny
            self.vx[j] += vn * nx; self.vy[j] += vn * ny
            overlap = (d - r) / 2.0
            self.x[i] += nx * overlap; self.y[i] += ny * overlap
            self.x[j] -= nx * overlap; self.y[j] -= ny * overlap
            

    def handle_walls(self, rad):
        mask = self.x < rad
        self.wall_impulse += np.sum(2.0 * m * np.abs(self.vx[mask]))
        self.wall_hits += np.count_nonzero(mask)
        self.x[mask] = rad; self.vx[mask] = np.abs(self.vx[mask]); self.flash[mask] = 1.0
        
        mask = self.x > L - rad
        self.wall_impulse += np.sum(2.0 * m * np.abs(self.vx[mask]))
        self.wall_hits += np.count_nonzero(mask)
        self.x[mask] = L - rad; self.vx[mask] = -np.abs(self.vx[mask]); self.flash[mask] = 1.0
        
        mask = self.y < rad
        self.wall_impulse += np.sum(2.0 * m * np.abs(self.vy[mask]))
        self.wall_hits += np.count_nonzero(mask)
        self.y[mask] = rad; self.vy[mask] = np.abs(self.vy[mask]); self.flash[mask] = 1.0
        
        mask = self.y > L - rad
        self.wall_impulse += np.sum(2.0 * m * np.abs(self.vy[mask]))
        self.wall_hits += np.count_nonzero(mask)
        self.y[mask] = L - rad; self.vy[mask] = -np.abs(self.vy[mask]); self.flash[mask] = 1.0

    def step(self):
        self.flash *= 0.85
        rad = RAD_IDEAL if MODE == "ideal" else SIGMA * 0.5
        
        if MODE == "ideal":
            self.x += self.vx * DT
            self.y += self.vy * DT
            self.handle_walls(rad)
            self.elastic_collisions()
        else:
            self.vx += 0.5 * DT * self.fx / m
            self.vy += 0.5 * DT * self.fy / m
            self.x += self.vx * DT
            self.y += self.vy * DT
            
            self.handle_walls(rad)
            self.elastic_collisions()
            
            
            self.vx += 0.5 * DT * self.fx / m
            self.vy += 0.5 * DT * self.fy / m
            
            
        self.meas_time += DT

    def measurements(self):
        S = L * L
        v2 = self.vx ** 2 + self.vy ** 2
        mean_v2 = np.mean(v2)
        mean_v = np.mean(np.sqrt(v2))
        T = m * mean_v2 / (DIM * kB)
        perimeter = 4.0 * L
        P_hits = self.wall_impulse / (perimeter * self.meas_time) if self.meas_time > 0 else 0.0
        hit_rate = self.wall_hits / self.meas_time if self.meas_time > 0 else 0.0
        P_mkt = N * m * mean_v2 / (DIM * S)
        if MODE == "real":
            denom = S - N * B_VDW
            if denom > 1e-6:
                P_vdw = N * kB * T / denom - A_VDW * (N ** 2) / (S ** 2)
            else:
                P_vdw = N * kB * T / S - A_VDW * (N ** 2) / (S ** 2)
            P_kin = N * kB * T / S
            P_theory = P_vdw
        else:
            P_kin = P_mkt
            P_vdw = P_mkt
            P_theory = P_mkt
        return dict(S=S, T=T, mean_v=mean_v, mean_v2=mean_v2, P_hits=P_hits, hit_rate=hit_rate,
                    P_mkt=P_mkt, P_kin=P_kin, P_vdw=P_vdw, P_theory=P_theory)

gas = GasSystem()

plt.rcParams.update({
    "figure.facecolor": "#0f0f14", "axes.facecolor": "#0a0a0f",
    "axes.edgecolor": "#444", "text.color": "#e8e8ec",
    "axes.labelcolor": "#c8c8d0", "xtick.color": "#888",
    "ytick.color": "#888", "font.size": 9,
})

fig = plt.figure(figsize=(15, 8.5))
fig.subplots_adjust(bottom=0.25, top=0.95, left=0.05, right=0.95)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.4, 1, 1], height_ratios=[1, 1], hspace=0.35, wspace=0.30)

ax_box   = fig.add_subplot(gs[:, 0])
ax_maxw  = fig.add_subplot(gs[0, 1])
ax_press = fig.add_subplot(gs[1, 1])
ax_vdw   = fig.add_subplot(gs[:, 2])

ax_box.set_xlim(0, L); ax_box.set_ylim(0, L)
ax_box.set_aspect("equal"); ax_box.set_xticks([]); ax_box.set_yticks([])
for s in ax_box.spines.values():
    s.set_color("#10b981"); s.set_linewidth(2)
scat = ax_box.scatter(gas.x, gas.y, c="#3b82f6", edgecolors="none")  
box_title = ax_box.set_title("", color="#10b981", fontweight="bold")

ax_maxw.set_xlabel("скорость |v|"); ax_maxw.set_ylabel("плотность F(v)")

ax_press.set_xlabel("кадр")
press_hist, theory_hist = [], []
(line_p,) = ax_press.plot([], [], color="#10b981", lw=2, label="P по ударам")
(line_t,) = ax_press.plot([], [], color="#3b82f6", lw=2, ls="--", label="P Ван-дер-Ваальса")
ax_press.legend(fontsize=7, loc="upper right", framealpha=0.3)

vdw_title = ax_vdw.set_title("Изотермы Ван-дер-Ваальса", fontsize=10, color="#e8e8ec")

def apply_axis_units():
    fmt_p_press = make_tick_formatter("Па", area=False, ref_value=conv_P(P_MAX_PLOT))
    ax_press.yaxis.set_major_formatter(fmt_p_press)
    ax_press.set_ylabel(f"P, {getattr(fmt_p_press.func,'unit',u_P())}")

    
    fmt_s = make_tick_formatter("м²", area=True, ref_value=conv_S(S_MAX_PLOT))
    ax_vdw.xaxis.set_major_formatter(fmt_s)
    ax_vdw.set_xlabel(f"Площадь сосуда S (Объём V), {getattr(fmt_s.func,'unit',u_S())}")

    
    fmt_p = make_tick_formatter("Па", area=False, ref_value=conv_P(P_MAX_PLOT))
    ax_vdw.yaxis.set_major_formatter(fmt_p)
    p_unit = getattr(fmt_p.func, 'unit', u_P())
    if MODE == "ideal" or EPS <= 1e-6:
        ax_vdw.set_ylabel(f"Давление P (идеальный газ), {p_unit}")
    else:
        ax_vdw.set_ylabel(f"Давление Ван-дер-Ваальса P, {p_unit}")

S_MIN_PLOT, S_MAX_PLOT = 8.0, 200.0
P_MAX_PLOT = 12.0  
ISO_TEMPS = [0.4, 0.7, 1.1, 1.6, 2.5]
ISO_COLORS = ["#3b82f6", "#22d3ee", "#10b981", "#f59e0b", "#f43f5e"]

def iso_s_space():
    return np.linspace(S_MIN_PLOT, S_MAX_PLOT, 800)

def compute_isotherm(T_iso, S):
    b_tot = N * B_VDW
    denom = S - b_tot
    P = np.where(denom > 1e-3,
                 N * kB * T_iso / denom - A_VDW * (N**2) / (S**2),
                 np.nan)
    return P

S_space = iso_s_space()
isotherm_lines = []
for k, T_iso in enumerate(ISO_TEMPS):
    (line,) = ax_vdw.plot([], [], lw=1.4, alpha=0.6,
                          color=ISO_COLORS[k % len(ISO_COLORS)], label=f"T = {T_iso:.1f}")
    isotherm_lines.append([line, T_iso])

def redraw_isotherms():
    for line, T_iso in isotherm_lines:
        if MODE == "ideal":
            P_iso = N * kB * T_iso / S_space
        else:
            P_iso = compute_isotherm(T_iso, S_space)
        line.set_data(conv_S(S_space), conv_P(P_iso))
        line.set_label(f"T = {fmt_val(T_iso,conv_T,u_T())}")
    ax_vdw.legend(fontsize=7, loc="upper right", framealpha=0.3)

def apply_vdw_limits():
    ax_vdw.set_xlim(conv_S(S_MIN_PLOT - 5), conv_S(S_MAX_PLOT))
    ax_vdw.set_ylim(0, conv_P(P_MAX_PLOT))

(dynamic_iso_line,) = ax_vdw.plot([], [], lw=2.2, ls="--", color="#ffffff", label="Текущая T (Теория)")

(crit_pt,) = ax_vdw.plot([], [], "o", color="#ffffff", ms=8,
                         markeredgecolor="#10b981", markeredgewidth=1.6, label="Крит. точка K")

def apply_vdw_labels():
    if MODE == "ideal" or EPS <= 1e-6:
        vdw_title.set_text("Изотермы идеального газа")
    else:
        vdw_title.set_text("Изотермы Ван-дер-Ваальса")
    apply_axis_units()

def update_crit_pt_position():
    in_range = (MODE == "real" and EPS > 1e-6 and A_VDW > 0 and P_C > 0
                and S_MIN_PLOT <= V_C <= S_MAX_PLOT and P_C <= P_MAX_PLOT)
    if in_range:
        crit_pt.set_data([conv_S(V_C)], [conv_P(P_C)])
        crit_pt.set_visible(True)
        crit_pt.set_label("Крит. точка K")
    else:
        crit_pt.set_data([], [])
        crit_pt.set_visible(False)
        crit_pt.set_label(" ε=0")
    ax_vdw.legend(fontsize=7, loc="upper right", framealpha=0.3)

apply_vdw_limits()
redraw_isotherms()
apply_vdw_labels()
update_crit_pt_position()

(vdw_pt,) = ax_vdw.plot([], [], "o", color="#f43f5e", ms=11, markeredgecolor="#fff", markeredgewidth=1.5)
vdw_trail_x, vdw_trail_y = [], []
(vdw_trail,) = ax_vdw.plot([], [], "-", color="#f43f5e", alpha=0.35, lw=1.5)

info_text = fig.text(0.015, 0.02, "", fontsize=9, family="monospace", color="#c8c8d0", va="bottom")

eq_text = fig.text(0.18, 0.295, "", fontsize=14, color="#ffffff", ha="center", va="center")
eq_sub = fig.text(0.18, 0.235, "", fontsize=9, color="#d0d0d8", ha="center", va="center")
eq_calc = fig.text(0.18, 0.195, "", fontsize=9, color="#9ca3af", ha="center", va="center", family="monospace")
eq_pcalc = fig.text(0.18, 0.16, "", fontsize=9.5, color="#10b981", ha="center", va="center", family="monospace")

units_note = fig.text(
    0.18, 0.125, "",
    fontsize=7.5, color="#666", ha="center", va="center", style="italic",
)

def update_eq_text():
    if MODE == "ideal":
        eq_text.set_text(r"$P \, S = N\, k_B\, T$")
        eq_sub.set_text("идеальный газ: молекулы-точки, без взаимодействия")
    elif EPS <= 1e-6:
        eq_text.set_text(r"$P \, (S - N b) = N\, k_B\, T$")
        eq_sub.set_text("ε = 0: a = 0 ⇒ остаётся только объём молекул (жёсткие сферы)")
    else:
        eq_text.set_text(r"$\left(P + \dfrac{a\, N^2}{S^2}\right)(S - N b) = N\, k_B\, T$")
        eq_sub.set_text("реальный газ (Ван-дер-Ваальс): a > 0 (притяжение), b > 0 (объём)")

update_eq_text()

widget_color = '#1f2937'
hover_color = '#374151'

ax_btn_mode = fig.add_axes([0.45, 0.12, 0.12, 0.06])
btn_mode = Button(ax_btn_mode, f'Режим:\n{MODE.upper()}', color=widget_color, hovercolor=hover_color)
btn_mode.label.set_color('#e8e8ec')

ax_btn_reset = fig.add_axes([0.58, 0.12, 0.08, 0.06])
btn_reset = Button(ax_btn_reset, 'СБРОС', color='#7f1d1d', hovercolor='#991b1b')
btn_reset.label.set_color('#e8e8ec')

ax_btn_units = fig.add_axes([0.45, 0.045, 0.21, 0.05])
btn_units = Button(ax_btn_units, f'Единицы: {"СИ" if USE_SI else "LJ"}',
                   color=widget_color, hovercolor=hover_color)
btn_units.label.set_color('#e8e8ec')

ax_slider_L = fig.add_axes([0.75, 0.16, 0.2, 0.02])
slider_L = Slider(ax_slider_L, 'Размер сосуда (L)', 5.0, 14.0, valinit=L, color="#10b981")
slider_L.label.set_color('#e8e8ec'); slider_L.valtext.set_color('#e8e8ec')

ax_slider_V = fig.add_axes([0.75, 0.10, 0.2, 0.02])
slider_V = Slider(ax_slider_V, 'Ср. Скорость', 0.3, 5.0, valinit=V_MEAN_REAL if MODE=="real" else V_MEAN, color="#f59e0b")
slider_V.label.set_color('#e8e8ec'); slider_V.valtext.set_color('#e8e8ec')

ax_slider_E = fig.add_axes([0.75, 0.04, 0.2, 0.02])
slider_E = Slider(ax_slider_E, 'ε  ', 0.0, 3.0, valinit=EPS, color="#a855f7")
slider_E.label.set_color('#e8e8ec'); slider_E.valtext.set_color('#e8e8ec')

def apply_eps_visibility():
    vis = (MODE == "real")
    ax_slider_E.set_visible(vis)
    slider_E.set_active(vis)

def apply_slider_units():
    slider_L.label.set_text(f'Размер сосуда L, {u_L()}')
    slider_V.label.set_text(f'Ср. скорость, {u_VEL()}')
    slider_L.valtext.set_text(fmt_val(slider_L.val, conv_L, "").strip())
    slider_V.valtext.set_text(fmt_val(slider_V.val, conv_VEL, "").strip())

apply_eps_visibility()
apply_slider_units()

def clear_histories():
    press_hist.clear(); theory_hist.clear()
    vdw_trail_x.clear(); vdw_trail_y.clear()
    ax_press.set_xlim(0, 50)

def toggle_mode(event):
    global MODE, V_MEAN, V_MEAN_REAL
    MODE = "real" if MODE == "ideal" else "ideal"
    btn_mode.label.set_text(f'Режим:\n{MODE.upper()}')
    slider_V.set_val(V_MEAN_REAL if MODE == "real" else V_MEAN)
    apply_eps_visibility()
    
    if MODE == "ideal":
        redraw_isotherms()
        crit_pt.set_data([], [])
        crit_pt.set_visible(False)
        dynamic_iso_line.set_visible(False)
    else:
        redraw_isotherms()
        update_crit_pt_position()
        dynamic_iso_line.set_visible(True)
    apply_vdw_limits()
    apply_vdw_labels()
    update_eq_text()
    gas.reset()
    clear_histories()

def toggle_units(event):
    global USE_SI
    USE_SI = not USE_SI
    btn_units.label.set_text(f'Единицы: {"СИ" if USE_SI else "LJ"}')
    apply_vdw_limits()
    redraw_isotherms()
    apply_vdw_labels()
    update_crit_pt_position()
    apply_slider_units()
    clear_histories()

def reset_sim(event):
    gas.reset()
    clear_histories()

def update_L(val):
    global L
    rad = SIGMA * 0.5
    s = val / L if L > 1e-6 else 1.0
    c_old = L / 2.0
    c_new = val / 2.0
    gas.x = c_new + (gas.x - c_old) * s
    gas.y = c_new + (gas.y - c_old) * s
    L = val
    gas.x = np.clip(gas.x, rad, L - rad)
    gas.y = np.clip(gas.y, rad, L - rad)
    ax_box.set_xlim(0, L)
    ax_box.set_ylim(0, L)
    if MODE == "real":
        gas.compute_forces_lj()
    gas.reset_measurements()
    slider_L.valtext.set_text(fmt_val(val, conv_L, "").strip())

def update_V(val):
    global V_MEAN, V_MEAN_REAL
    current_v = np.mean(np.sqrt(gas.vx**2 + gas.vy**2))
    if current_v > 1e-5:
        factor = val / current_v
        gas.vx *= factor
        gas.vy *= factor
    if MODE == "ideal":
        V_MEAN = val
    else:
        V_MEAN_REAL = val
    gas.reset_measurements()
    slider_V.valtext.set_text(fmt_val(val, conv_VEL, "").strip())

def update_E(val):
    global EPS, S_space
    EPS = val
    update_vdw_constants()
    gas.reset_measurements()
    vdw_trail_x.clear(); vdw_trail_y.clear()

    S_space = iso_s_space()
    redraw_isotherms()

    apply_vdw_labels()
    update_crit_pt_position()
    update_eq_text()

btn_mode.on_clicked(toggle_mode)
btn_reset.on_clicked(reset_sim)
btn_units.on_clicked(toggle_units)
slider_L.on_changed(update_L)
slider_V.on_changed(update_V)
slider_E.on_changed(update_E)

def update(_):
    for _ in range(40): 
        gas.step()

    M = gas.measurements()

    scat.set_offsets(np.c_[gas.x, gas.y])
    v = np.sqrt(gas.vx ** 2 + gas.vy ** 2)
    t = np.clip(v / (V_MEAN * 2.0 if MODE=="ideal" else V_MEAN_REAL * 2.0), 0, 1)
    colors = np.zeros((N, 3))
    colors[:, 0] = 0.23 + 0.77 * t
    colors[:, 1] = 0.51 - 0.3 * np.abs(t - 0.5)
    colors[:, 2] = 0.96 - 0.8 * t
    colors = np.clip(colors + gas.flash[:, None] * 0.5, 0, 1)
    scat.set_color(colors)

    bbox = ax_box.get_window_extent()
    if bbox.width > 1:
        if MODE == "ideal":
            s_marker = IDEAL_MARKER_PX
        else:
            points_per_unit = (bbox.width / L) / (fig.dpi / 72.0)
            diameter = SIGMA
            s_marker = (points_per_unit * diameter) ** 2
        scat.set_sizes([s_marker] * N)

    if MODE == "ideal":
        box_label = "ИДЕАЛЬНЫЙ (МКТ)"
    else:
        box_label = "ИДЕАЛЬНЫЙ (ε=0)" if EPS <= 1e-6 else "РЕАЛЬНЫЙ (ЛД)"
    box_title.set_text(f"{box_label}   N={N}, L={fmt_val(L,conv_L,u_L())}")

    ax_maxw.cla()
    ax_maxw.set_title("Распределение скоростей", fontsize=10, color="#e8e8ec")
    vmax = max(M['mean_v'] * 3.0, 1.0)
    vel_k = VEL_FACTOR if USE_SI else 1.0  
    ax_maxw.hist(conv_VEL(v), bins=24, range=(0, conv_VEL(vmax)),
                 density=True, color="#10b981", alpha=0.55)
    T_curr = M["T"]
    if T_curr > 0:
        vv = np.linspace(0, vmax, 200)
        f_theo = (m / (kB * T_curr)) * vv * np.exp(-m * vv ** 2 / (2 * kB * T_curr))
        
        ax_maxw.plot(conv_VEL(vv), f_theo / vel_k, color="#3b82f6", lw=2.5)

    fmt_v = make_tick_formatter("м/с", area=False, ref_value=conv_VEL(vmax))
    ax_maxw.xaxis.set_major_formatter(fmt_v)
    ax_maxw.set_xlabel(f"Скорость |v|, {getattr(fmt_v.func,'unit',u_VEL())}")
    ax_maxw.set_ylabel("Плотность F(v)")

    press_hist.append(M["P_hits"])
    theory_hist.append(M["P_theory"])
    if len(press_hist) > 200:
        press_hist.pop(0); theory_hist.pop(0)

    if press_hist:
        xs = range(len(press_hist))
        line_p.set_data(xs, [conv_P(p) for p in press_hist])
        line_t.set_data(xs, [conv_P(p) for p in theory_hist])
        line_t.set_label("P Ван-дер-Ваальса" if MODE == "real" else "P по МКТ")
        ax_press.legend(fontsize=7, loc="upper right", framealpha=0.3)
        ax_press.set_xlim(0, max(50, len(press_hist)))
        recent = press_hist[-40:] + theory_hist[-40:]
        scale = np.median(recent) if recent else 1e-3
        ymax = conv_P(max(scale * 2.2, 1e-3))
        ax_press.set_ylim(0, ymax)

    if MODE == "real":
        S = M["S"]
        P_real = M["P_vdw"]
        vdw_pt.set_data([conv_S(S)], [conv_P(P_real)])
        vdw_trail_x.append(S); vdw_trail_y.append(P_real)
        if len(vdw_trail_x) > 60:
            vdw_trail_x.pop(0); vdw_trail_y.pop(0)
        vdw_trail.set_data([conv_S(s) for s in vdw_trail_x],
                           [conv_P(p) for p in vdw_trail_y])
        P_dyn = compute_isotherm(T_curr, S_space)
        dynamic_iso_line.set_data(conv_S(S_space), conv_P(P_dyn))
        dynamic_iso_line.set_visible(True)
    else:
        vdw_pt.set_data([], [])
        vdw_trail.set_data([], [])
        dynamic_iso_line.set_visible(False)

    S_now = M['S']
    NkT = N * kB * M['T']
    if MODE == "ideal":
        lhs = M['P_hits'] * S_now
        eq_calc.set_text(f"P·S = {fmt_val(lhs,conv_E,u_E())}   ≈   N·k·T = {fmt_val(NkT,conv_E,u_E())}")
        P_formula = NkT / S_now
        eq_pcalc.set_text(f"P = N·k·T/S = {fmt_val(P_formula,conv_P,u_P())}")
    elif EPS <= 1e-6:
        lhs = M['P_vdw'] * (S_now - N * B_VDW)
        eq_calc.set_text(f"P·(S−Nb) = {fmt_val(lhs,conv_E,u_E())}   ≈   N·k·T = {fmt_val(NkT,conv_E,u_E())}")
        P_formula = NkT / (S_now - N * B_VDW)
        eq_pcalc.set_text(f"P = N·k·T/(S−Nb) = {fmt_val(P_formula,conv_P,u_P())}")
    else:
        a_term = A_VDW * N**2 / S_now**2
        lhs = (M['P_vdw'] + a_term) * (S_now - N * B_VDW)
        eq_calc.set_text(f"(P+aN²/S²)(S−Nb) = {fmt_val(lhs,conv_E,u_E())}   ≈   N·k·T = {fmt_val(NkT,conv_E,u_E())}")
        P_formula = NkT / (S_now - N * B_VDW) - a_term
        eq_pcalc.set_text(f"P = N·k·T/(S−Nb) − a·N²/S² = {fmt_val(P_formula,conv_P,u_P())}")

    if MODE == "ideal":
        info = (
            f"ИДЕАЛЬНЫЙ ГАЗ\n"
            f"T = {fmt(M['T'],'T')}\n"
            f"P по ударам = {fmt(M['P_hits'],'P')}\n"
            f"P по МКТ    = {fmt(M['P_mkt'],'P')}"
        )
    else:
        if EPS <= 1e-6:
            info = (
                f"ИДЕАЛЬНЫЙ ГАЗ (ε = 0: жёсткие сферы)\n"
                f"T = {fmt(M['T'],'T')}   Площадь(S) = {fmt(M['S'],'S')}   ε = {EPS:.2f}\n"
                f"P по ударам = {fmt(M['P_hits'],'P')}    P Ван-дер-Ваальса = {fmt(M['P_vdw'],'P')}"
            )
        else:
            info = (
                f"РЕАЛЬНЫЙ ГАЗ\n"
                f"T = {fmt(M['T'],'T')}   Площадь(S) = {fmt(M['S'],'S')}   ε = {EPS:.2f}\n"
                f"P по ударам = {fmt(M['P_hits'],'P')}    P Ван-дер-Ваальса = {fmt(M['P_vdw'],'P')}"
            )
    info_text.set_text(info)

    if USE_SI:
        units_note.set_text("единицы СИ (эталон — аргон: σ=3.40 Å, ε/k=120 К, m=39.95 а.е.м.)")
    else:
        units_note.set_text("приведённые единицы Леннард-Джонса")

    return scat,

ani = FuncAnimation(fig, update, interval=25, blit=False, cache_frame_data=False, save_count=1)

if __name__ == "__main__":
    plt.show()
