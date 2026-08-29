import numpy as np
import matplotlib.pyplot as plt

from model.car import Car
from controller.pid import PID
from controller.lqr import LQR


def main():
    # ==================== 参数 ====================
    dt, T = 0.01, 20.0
    x0 = [1.0, 0.0]
    u_min, u_max = -10.0, 10.0
    reference = 0.0

    Q = np.diag([10.0, 1.0])
    R = np.array([[0.1]])

    # 扰动：5s 后加入恒定 0.3
    disturbance_time = 5.0
    disturbance = 0.3

    # ==================== 创建对象 ====================
    def create_car():
        car = Car(
            wn=1.0,
            zeta=0.5,
            gain=1.0,
            dt=dt,
            x0=x0,
            u_min=u_min,
            u_max=u_max,
            random_seed=1234,
        )

        # 测量误差
        car.set_measurement_bias(
            position_bias=0.02,
            velocity_bias=-0.01,
        )

        car.set_measurement_noise(
            position_std=0.01,
            velocity_std=0.02,
        )

        car.set_quantization(
            position_resolution=0.002,
            velocity_resolution=0.005,
        )

        # 设置扰动，但开始时关闭
        car.set_constant_disturbance(
            disturbance,
            enable=False,
        )

        return car

    car_pid = create_car()
    car_lqr = create_car()

    # ==================== 控制器 ====================
    pid = PID(
        kp=9.0,
        ki=1.0,
        kd=4.0,
        dt=dt,
        u_min=u_min,
        u_max=u_max,
    )

    lqr = LQR(
        A=car_lqr.A,
        B=car_lqr.B,
        Q=Q,
        R=R,
        u_min=u_min,
        u_max=u_max,
    )

    print("LQR K =", lqr.K)

    # ==================== 数据 ====================
    time = []

    pid_pos, pid_vel, pid_u = [], [], []
    lqr_pos, lqr_vel, lqr_u = [], [], []

    pid_sensor_error = []
    lqr_sensor_error = []

    J_pid = J_lqr = 0.0
    IAE_pid = IAE_lqr = 0.0
    energy_pid = energy_lqr = 0.0

    # ==================== 仿真 ====================
    while car_pid.time < T:
        t = car_pid.time

        # 5 秒后加入恒定外扰
        if t >= disturbance_time:
            car_pid.enable_disturbance()
            car_lqr.enable_disturbance()

        # 传感器采样
        xm_pid = car_pid.sample_state()
        xm_lqr = car_lqr.sample_state()

        # 真实状态
        x_pid = car_pid.state.copy()
        x_lqr = car_lqr.state.copy()

        # 控制
        u_pid = pid.update(
            reference,
            xm_pid[0],
            xm_pid[1],
        )

        u_lqr = lqr.update(xm_lqr)

        # 性能指标
        J_pid += (x_pid @ Q @ x_pid + R[0, 0] * u_pid**2) * dt
        J_lqr += (x_lqr @ Q @ x_lqr + R[0, 0] * u_lqr**2) * dt

        IAE_pid += abs(x_pid[0]) * dt
        IAE_lqr += abs(x_lqr[0]) * dt

        energy_pid += u_pid**2 * dt
        energy_lqr += u_lqr**2 * dt

        # 记录
        time.append(t)

        pid_pos.append(x_pid[0])
        pid_vel.append(x_pid[1])
        pid_u.append(u_pid)

        lqr_pos.append(x_lqr[0])
        lqr_vel.append(x_lqr[1])
        lqr_u.append(u_lqr)

        pid_sensor_error.append(xm_pid[0] - x_pid[0])
        lqr_sensor_error.append(xm_lqr[0] - x_lqr[0])

        # 更新系统
        car_pid.step(u_pid)
        car_lqr.step(u_lqr)

    # ==================== 指标 ====================
    print("\n========== PID vs LQR ==========")
    print(f"J       : PID={J_pid:.4f}, LQR={J_lqr:.4f}")
    print(f"IAE     : PID={IAE_pid:.4f}, LQR={IAE_lqr:.4f}")
    print(f"Energy  : PID={energy_pid:.4f}, LQR={energy_lqr:.4f}")
    print(f"Max |u| : PID={max(map(abs, pid_u)):.4f}, "
          f"LQR={max(map(abs, lqr_u)):.4f}")

    # ==================== 一个窗口绘图 ====================
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    # 位置
    ax[0, 0].plot(time, pid_pos, label="PID")
    ax[0, 0].plot(time, lqr_pos, label="LQR")
    ax[0, 0].axhline(reference, linestyle="--", label="Reference")
    ax[0, 0].set_title("Position")

    # 速度
    ax[0, 1].plot(time, pid_vel, label="PID")
    ax[0, 1].plot(time, lqr_vel, label="LQR")
    ax[0, 1].set_title("Velocity")

    # 控制量
    ax[1, 0].plot(time, pid_u, label="PID")
    ax[1, 0].plot(time, lqr_u, label="LQR")
    ax[1, 0].set_title("Control Input")

    # 传感器位置误差
    ax[1, 1].plot(time, pid_sensor_error, label="PID")
    ax[1, 1].plot(time, lqr_sensor_error, label="LQR")
    ax[1, 1].set_title("Position Measurement Error")

    for a in ax.flat:
        a.axvline(
            disturbance_time,
            linestyle=":",
            label="Disturbance",
        )
        a.set_xlabel("Time (s)")
        a.grid()
        a.legend()

    fig.suptitle("PID vs LQR")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()