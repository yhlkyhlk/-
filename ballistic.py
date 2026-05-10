import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import streamlit as st
from scipy.integrate import solve_ivp

# ====================== 物理模型 ======================
def projectile_with_drag(t, state, m, r, Cd, rho, g=9.81):
    x, y, vx, vy = state
    v = np.sqrt(vx**2 + vy**2)
    if v < 1e-6:
        ax = ay = 0
    else:
        k = 0.5 * Cd * rho * np.pi * r**2 / m
        ax = -k * v * vx
        ay = -g - k * v * vy
    return [vx, vy, ax, ay]

def simulate_trajectory(v0, theta_deg, m, r, Cd, rho, max_t=300):
    theta = np.radians(theta_deg)
    u0 = [0.0, 0.0, v0 * np.cos(theta), v0 * np.sin(theta)]
    
    def hit_ground(t, y): return y[1]
    hit_ground.terminal = True
    hit_ground.direction = -1
    
    sol = solve_ivp(
        fun=lambda t, y: projectile_with_drag(t, y, m, r, Cd, rho),
        t_span=(0, max_t),
        y0=u0,
        method='RK45',
        events=hit_ground,
        rtol=1e-6,
        atol=1e-8
    )
    return sol.t, sol.y[0], sol.y[1]

# ====================== 获取射程 ======================
def get_range(v0, theta_deg, m, r, Cd, rho):
    _, x, y = simulate_trajectory(v0, theta_deg, m, r, Cd, rho)
    return x[-1]

# ====================== 静态轨迹图 ======================
def plot_trajectory(v0, theta_deg, m, r, Cd, rho, show_no_drag=True):
    t, x, y = simulate_trajectory(v0, theta_deg, m, r, Cd, rho)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(x, y, 'b-', linewidth=2.5, label='带空气阻力')
    
    if show_no_drag:
        theta = np.radians(theta_deg)
        g = 9.81
        t_flight = 2 * v0 * np.sin(theta) / g
        t_no = np.linspace(0, t_flight, 300)
        x_no = v0 * np.cos(theta) * t_no
        y_no = v0 * np.sin(theta) * t_no - 0.5 * g * t_no**2
        ax.plot(x_no, y_no, 'r--', linewidth=2, label='无空气阻力')
    
    ax.set_xlabel('水平距离 (m)', fontsize=12)
    ax.set_ylabel('高度 (m)', fontsize=12)
    ax.set_title(f'炮弹弹道轨迹 (v₀={v0} m/s, θ={theta_deg}°)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.axhline(0, color='black', linewidth=0.8)
    
    max_range = x[-1]
    max_height = np.max(y)
    ax.text(0.02, 0.95, f'最大射程: {max_range:.1f} m\n最大高度: {max_height:.1f} m\n飞行时间: {t[-1]:.2f} s',
            transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8))
    
    st.pyplot(fig)

# ====================== 动画 ======================
def create_animation(v0, theta_deg, m, r, Cd, rho):
    t, x, y = simulate_trajectory(v0, theta_deg, m, r, Cd, rho)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, max(x)*1.05)
    ax.set_ylim(0, max(y)*1.15)
    ax.set_xlabel('水平距离 (m)')
    ax.set_ylabel('高度 (m)')
    ax.grid(True, alpha=0.3)
    ax.set_title(f'炮弹实时动画 (v₀={v0} m/s, θ={theta_deg}°)')
    
    line, = ax.plot([], [], 'b-', linewidth=2.5)
    ball, = ax.plot([], [], 'ro', markersize=12)
    trail, = ax.plot([], [], 'b-', alpha=0.5, linewidth=1.5)
    
    def init():
        line.set_data([], [])
        ball.set_data([], [])
        trail.set_data([], [])
        return line, ball, trail
    
    def animate(i):
        line.set_data(x[:i+1], y[:i+1])
        ball.set_data([x[i]], [y[i]])
        trail.set_data(x[:i+1], y[:i+1])
        return line, ball, trail
    
    ani = FuncAnimation(fig, animate, frames=len(t), init_func=init, interval=25, blit=True)
    return ani, fig

# ====================== Streamlit 主界面 ======================
def main():
    st.title("🎯 炮弹弹道轨迹仿真（带空气阻力 + 最优角度分析）")
    st.markdown("**大学生数值仿真项目**")

    col1, col2 = st.columns(2)
    
    with col1:
        v0 = st.slider("初速度 v₀ (m/s)", 100, 1200, 800)
        theta = st.slider("发射角度 θ (度)", 5, 85, 35)   # 默认35°
        m = st.slider("炮弹质量 m (kg)", 1.0, 100.0, 43.0)
        r = st.slider("炮弹半径 r (m)", 0.01, 0.2, 0.0775, format="%.4f")
    
    with col2:
        Cd = st.slider("阻力系数 Cd", 0.1, 0.8, 0.30, format="%.2f")
        rho = st.slider("空气密度 ρ (kg/m³)", 0.8, 1.4, 1.225, format="%.3f")
        show_no_drag = st.checkbox("显示无阻力对比曲线", value=False)
        show_anim = st.checkbox("显示运动动画", value=True)

    if st.button("🚀 开始仿真", type="primary"):
        with st.spinner("正在数值求解..."):
            plot_trajectory(v0, theta, m, r, Cd, rho, show_no_drag)
            
            range_val = get_range(v0, theta, m, r, Cd, rho)
            st.success(f"**当前射程**: {range_val/1000:.2f} km")

            # ====================== 最优角度分析 ======================
            if st.checkbox("🔍 显示不同角度射程对比（寻找最佳发射角）", value=True):
                st.subheader("📈 发射角度 vs 射程")
                
                angles = np.arange(20, 61, 2)
                ranges = []
                progress_bar = st.progress(0)
                
                for i, ang in enumerate(angles):
                    rng = get_range(v0, ang, m, r, Cd, rho)
                    ranges.append(rng)
                    progress_bar.progress((i + 1) / len(angles))
                
                fig_opt, ax_opt = plt.subplots(figsize=(10, 6))
                ax_opt.plot(angles, ranges, 'bo-', linewidth=2, markersize=6)
                ax_opt.set_xlabel('发射角度 (°)')
                ax_opt.set_ylabel('水平射程 (m)')
                ax_opt.set_title('不同发射角度下的射程')
                ax_opt.grid(True)
                
                best_idx = np.argmax(ranges)
                best_angle = angles[best_idx]
                best_range = ranges[best_idx]
                
                ax_opt.plot(best_angle, best_range, 'r*', markersize=18, 
                           label=f'最佳角度 ≈ {best_angle}°')
                ax_opt.legend()
                st.pyplot(fig_opt)
                
                st.success(f"**最优发射角度约为 {best_angle}°，最大射程 {best_range/1000:.2f} km**")

            # ====================== 动画 ======================
            if show_anim:
                st.subheader("🎥 实时运动动画")
                with st.spinner("生成动画中..."):
                    ani, fig = create_animation(v0, theta, m, r, Cd, rho)
                    gif_path = "trajectory_animation.gif"
                    ani.save(gif_path, writer='pillow', fps=30)
                    st.image(gif_path, use_column_width=True)

                    with open(gif_path, "rb") as file:
                        st.download_button(
                            label="📥 下载 GIF 动画",
                            data=file,
                            file_name=f"炮弹_{v0}ms_{theta}°.gif",
                            mime="image/gif"
                        )

if __name__ == "__main__":
    main()