import numpy as np
import matplotlib.pyplot as plt

# parameters
T = 60.0            # total simulation time 
dt = 0.1            # time step
t = np.arange(0, T, dt)
N = len(t)

v_set = 60.0        # target conveyor speed
tau   = 1.0         # motor time constant
K     = 1.5         # motor gain
alpha = 0.8         # load disturbance coefficient

#Load Profile: W(t), H(t) 
key_t = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]   #key time points
key_L = [0, 0, 0.1, 0.6, 1.0, 1.0, 0.8, 0.4, 0, 0, 0.2, 0, 0]   #load intensity
L = np.interp(t, key_t, key_L)          
W = L * 100.0     #load weight                       

L_lag = np.interp(np.maximum(t - 2.0, 0), key_t, key_L)
H = L_lag * 100.0     # material level

#fuzzy logic
def trimf(x, a, b, c):
    """Triangular membership function"""
    if x <= a:
        return 0.0 if b > a else 1.0
    elif x <= b:
        return (x - a) / (b - a) if b > a else 1.0
    elif x <= c:
        return (c - x) / (c - b) if c > b else 1.0
    else:
        return 0.0

def mem_w(x):
    """Membership functions for Load Weight: Light / Medium / Heavy"""
    return {'Light': trimf(x, 0, 0, 50),
            'Medium': trimf(x, 0, 50, 100),
            'Heavy': trimf(x, 50, 100, 100)}

def mem_h(x):
    """Membership functions for Material Level: Low / Medium / High"""
    return {'Low': trimf(x, 0, 0, 50),
            'Medium': trimf(x, 0, 50, 100),
            'High': trimf(x, 50, 100, 100)}

# 3x3 Rule Base: mapping (Weight, Level) to PWM constant
rule_out = {
    ('Light', 'Low'): 40, ('Light', 'Medium'): 40, ('Light', 'High'): 50,
    ('Medium', 'Low'): 50, ('Medium', 'Medium'): 60, ('Medium', 'High'): 70,
    ('Heavy', 'Low'): 65, ('Heavy', 'Medium'): 72, ('Heavy', 'High'): 72,
}

def fuzzy_controller(w, h):
    """Input load weight w and level h, output PWM duty cycle"""
    mw = mem_w(w)
    mh = mem_h(h)
    num, den = 0.0, 0.0
    for (wl, hl), u in rule_out.items():
        s = min(mw[wl], mh[hl])         
        num += s * u
        den += s
    return num / den if den > 0 else 50.0

# hardware plantform：conveyor belt motor
def plant_step(v, u, load):
    """First-order inertia model with load disturbance, returns next speed"""
    dv = (-v + K * u / (1.0 + alpha * load)) / tau
    v_next = v + dt * dv
    return max(0.0, min(v_next, 150.0))

#three control strategies
def run_fixed_pwm():
    v, vs, us = 0.0, [], []
    for k in range(N):
        u = 72.0                         # full load
        v = plant_step(v, u, L[k])
        vs.append(v); us.append(u)
    return np.array(vs), np.array(us)

def run_pid():
    v, integral, e_prev = 0.0, 0.0, 0.0
    Kp, Ki, Kd = 1.2, 0.6, 0.08
    vs, us = [], []
    for k in range(N):
        e = v_set - v
        integral += e * dt
        integral = np.clip(integral, -50, 50)
        de = (e - e_prev) / dt
        e_prev = e
        u = np.clip(Kp * e + Ki * integral + Kd * de, 0, 100)
        v = plant_step(v, u, L[k])
        vs.append(v); us.append(u)
    return np.array(vs), np.array(us)

def run_fuzzy():
    v, vs, us = 0.0, [], []
    for k in range(N):
        u = fuzzy_controller(W[k], H[k])
        v = plant_step(v, u, L[k])
        vs.append(v); us.append(u)
    return np.array(vs), np.array(us)


v_fixed, u_fixed = run_fixed_pwm()
v_pid,   u_pid   = run_pid()
v_fuzzy, u_fuzzy = run_fuzzy()

# Performance Metrics
def metrics(v, u, name):
    energy = np.sum(u / 100.0) * dt
    rms_err = np.sqrt(np.mean((v - v_set) ** 2))  #tracking accuracy
    std_v = np.std(v)     #speed stability
    idx = (t >= 20) & (t <= 30)  # full load
    mean_err_full = np.mean(np.abs(v[idx] - v_set))    #anti-distrubance ability
    return dict(name=name, energy=energy, rms_err=rms_err,
                std_v=std_v, mean_err_full=mean_err_full)

m_fixed = metrics(v_fixed, u_fixed, 'Fixed PWM')
m_pid   = metrics(v_pid,   u_pid,   'PID')
m_fuzzy = metrics(v_fuzzy, u_fuzzy, 'Fuzzy')

print('=' * 64)
print(f"{'Strategy':<12}{'Energy':>10}{'RMS Error':>12}{'Std Dev':>14}{'Full-Load':>12}")
for m in [m_fixed, m_pid, m_fuzzy]:
    print(f"{m['name']:<12}{m['energy']:>10.2f}{m['rms_err']:>12.2f}"
          f"{m['std_v']:>14.2f}{m['mean_err_full']:>12.2f}")
print('=' * 64)

# draw
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

axes[0].plot(t, W, label='Load Weight W')
axes[0].plot(t, H, '--', label='Material Level H')
axes[0].set_ylabel('Input (0-100)')
axes[0].legend(loc='upper right')
axes[0].set_title('Load Profile')
axes[0].grid(True)

axes[1].plot(t, v_fixed, '--', label='Fixed PWM')
axes[1].plot(t, v_pid,   '-.', label='PID')
axes[1].plot(t, v_fuzzy, '-',  label='Fuzzy')
axes[1].axhline(v_set, color='k', lw=0.8, label='Setpoint')
axes[1].set_ylabel('Speed')
axes[1].legend(loc='lower right')
axes[1].set_title('Speed Response')
axes[1].grid(True)

axes[2].plot(t, u_fixed, '--', label='Fixed PWM')
axes[2].plot(t, u_pid,   '-.', label='PID')
axes[2].plot(t, u_fuzzy, '-',  label='Fuzzy')
axes[2].set_ylabel('PWM Duty (%)')
axes[2].set_xlabel('Time (s)')
axes[2].legend(loc='upper right')
axes[2].set_title('Control Output')
axes[2].grid(True)

plt.tight_layout()
plt.savefig('comparison.png', dpi=150)
plt.show()


fig4, axes_bar = plt.subplots(2, 2, figsize=(12, 8))
fig4.suptitle('Comprehensive Performance Comparison', fontsize=16)

strategies = ['Fixed PWM', 'PID', 'Fuzzy']
colors = ['gray', 'orange', 'green']

energy_data = [m_fixed['energy'], m_pid['energy'], m_fuzzy['energy']]
rms_data    = [m_fixed['rms_err'], m_pid['rms_err'], m_fuzzy['rms_err']]
std_data    = [m_fixed['std_v'], m_pid['std_v'], m_fuzzy['std_v']]
full_data   = [m_fixed['mean_err_full'], m_pid['mean_err_full'], m_fuzzy['mean_err_full']]

# Energy
bars1 = axes_bar[0, 0].bar(strategies, energy_data, color=colors)
axes_bar[0, 0].set_title('Cumulative Energy ')
axes_bar[0, 0].bar_label(bars1, fmt='%.1f')  # 在柱子上显示具体数值

# RMS error (Accuracy)
bars2 = axes_bar[0, 1].bar(strategies, rms_data, color=colors)
axes_bar[0, 1].set_title('RMS Error')
axes_bar[0, 1].bar_label(bars2, fmt='%.1f')

# speed standard deviation (Stability)
bars3 = axes_bar[1, 0].bar(strategies, std_data, color=colors)
axes_bar[1, 0].set_title('Speed Standard Deviation')
axes_bar[1, 0].bar_label(bars3, fmt='%.1f')

# full load error(Robustness)
bars4 = axes_bar[1, 1].bar(strategies, full_data, color=colors)
axes_bar[1, 1].set_title('Full-Load Error')
axes_bar[1, 1].bar_label(bars4, fmt='%.1f')

plt.tight_layout()
plt.savefig('four_metrics_comparison.png', dpi=150)
plt.show()