import numpy as np
import matplotlib.pyplot as plt

from model.car import Car
from controller.pid import PID
from controller.lqr import LQR


def main():

    # ==========================================================
    # 公共参数
    # ==========================================================
    dt, T = 0.01, 20.0

    x0 = [1.0, 0.0]

    u_min, u_max = -10.0, 10.0

    # 指定位置
    reference = 5.0

    # LQR 权重
    Q = np.diag([10.0, 1.0])
    R = np.array([[0.1]])

    # 5 s 后加入恒定扰动
    disturbance_time = 5.0
    disturbance = 0.3


    # ==========================================================
    # 创建统一受控对象
    # ==========================================================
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

        # 测量偏置
        car.set_measurement_bias(
            position_bias=0.02,
            velocity_bias=-0.01,
        )

        # 测量噪声
        car.set_measurement_noise(
            position_std=0.01,
            velocity_std=0.02,
        )

        # 量化
        car.set_quantization(
            position_resolution=0.002,
            velocity_resolution=0.005,
        )

        # 外部扰动
        car.set_constant_disturbance(
            disturbance,
            enable=False,
        )

        return car


    # ==========================================================
    # PID 仿真
    # ==========================================================
    def run_pid():

        car = create_car()

        pid = PID(
            kp=9.0,
            ki=1.0,
            kd=4.0,
            dt=dt,
            u_min=u_min,
            u_max=u_max,
        )

        time = []
        position = []
        velocity = []
        control = []
        sensor_error = []

        J = 0.0
        IAE = 0.0
        energy = 0.0

        while car.time < T:

            t = car.time

            # 5 秒后打开扰动
            if t >= disturbance_time:
                car.enable_disturbance()

            # 传感器测量
            x_meas = car.sample_state()

            # 真实状态
            x_true = car.state.copy()

            # --------------------------------------------------
            # PID 控制
            #
            # e = reference - position
            # --------------------------------------------------
            u = pid.update(
                reference,
                x_meas[0],
                x_meas[1],
            )

            # 目标状态
            x_ref = np.array([
                reference,
                0.0,
            ])

            e = x_true - x_ref

            J += (
                e @ Q @ e
                + R[0, 0] * u**2
            ) * dt

            IAE += abs(
                x_true[0] - reference
            ) * dt

            energy += u**2 * dt

            # 保存
            time.append(t)
            position.append(x_true[0])
            velocity.append(x_true[1])
            control.append(u)

            sensor_error.append(
                x_meas[0] - x_true[0]
            )

            # 对象更新
            car.step(u)

        return {
            "time": np.array(time),
            "position": np.array(position),
            "velocity": np.array(velocity),
            "control": np.array(control),
            "sensor_error": np.array(sensor_error),
            "J": J,
            "IAE": IAE,
            "energy": energy,
        }


    # ==========================================================
    # LQR 仿真
    # ==========================================================
    def run_lqr():

        car = create_car()

        lqr = LQR(
            A=car.A,
            B=car.B,
            Q=Q,
            R=R,

            # 这里不在 LQR 内部限幅
            # 因为最终还有 u_ref
            u_min=None,
            u_max=None,
        )

        # ------------------------------------------------------
        # LQR 目标状态
        #
        # x_ref = [position_ref, velocity_ref]
        # ------------------------------------------------------
        x_ref = np.array([
            reference,
            0.0,
        ])

        # ------------------------------------------------------
        # 平衡输入
        #
        # Ax_ref + Bu_ref = 0
        #
        # 当前二阶对象可直接得到：
        #
        # u_ref = wn^2 / gain * reference
        # ------------------------------------------------------
        u_ref = (
            car.wn**2
            / car.gain
            * reference
        )

        print("LQR K =", lqr.K)
        print("x_ref =", x_ref)
        print("u_ref =", u_ref)

        time = []
        position = []
        velocity = []
        control = []
        sensor_error = []

        J = 0.0
        IAE = 0.0
        energy = 0.0

        while car.time < T:

            t = car.time

            # 5 秒后打开扰动
            if t >= disturbance_time:
                car.enable_disturbance()

            # 传感器测量
            x_meas = car.sample_state()

            # 真实状态
            x_true = car.state.copy()

            # --------------------------------------------------
            # LQR 控制
            #
            # u_feedback = -K(x - x_ref)
            #
            # u = u_ref + u_feedback
            #
            # 即：
            #
            # u = u_ref - K(x - x_ref)
            # --------------------------------------------------
            u_feedback = lqr.update(
                x_meas,
                reference=x_ref,
            )

            u = u_ref + u_feedback

            # 最终控制输入统一限幅
            u = np.clip(
                u,
                u_min,
                u_max,
            )

            # --------------------------------------------------
            # LQR 性能指标
            #
            # e = x - x_ref
            #
            # v = u - u_ref
            # --------------------------------------------------
            e = x_true - x_ref
            v = u - u_ref

            J += (
                e @ Q @ e
                + R[0, 0] * v**2
            ) * dt

            IAE += abs(
                x_true[0] - reference
            ) * dt

            energy += u**2 * dt

            # 保存
            time.append(t)
            position.append(x_true[0])
            velocity.append(x_true[1])
            control.append(u)

            sensor_error.append(
                x_meas[0] - x_true[0]
            )

            # 对象更新
            car.step(u)

        return {
            "time": np.array(time),
            "position": np.array(position),
            "velocity": np.array(velocity),
            "control": np.array(control),
            "sensor_error": np.array(sensor_error),
            "J": J,
            "IAE": IAE,
            "energy": energy,
            "u_ref": u_ref,
        }


    # ==========================================================
    # 分别运行 PID / LQR
    # ==========================================================
    pid_data = run_pid()

    lqr_data = run_lqr()


    # ==========================================================
    # 指标对比
    # ==========================================================
    print("\n========== PID vs LQR ==========")

    print(f"Reference = {reference}")

    print(
        f"J       : PID={pid_data['J']:.4f}, "
        f"LQR={lqr_data['J']:.4f}"
    )

    print(
        f"IAE     : PID={pid_data['IAE']:.4f}, "
        f"LQR={lqr_data['IAE']:.4f}"
    )

    print(
        f"Energy  : PID={pid_data['energy']:.4f}, "
        f"LQR={lqr_data['energy']:.4f}"
    )

    print(
        f"Max |u| : "
        f"PID={np.max(np.abs(pid_data['control'])):.4f}, "
        f"LQR={np.max(np.abs(lqr_data['control'])):.4f}"
    )


    # ==========================================================
    # 统一绘图
    # ==========================================================
    fig, ax = plt.subplots(
        2,
        2,
        figsize=(12, 8),
    )

    time = pid_data["time"]

    # -------------------- 位置 --------------------
    ax[0, 0].plot(
        time,
        pid_data["position"],
        label="PID",
    )

    ax[0, 0].plot(
        time,
        lqr_data["position"],
        label="LQR",
    )

    ax[0, 0].axhline(
        reference,
        linestyle="--",
        label="Reference",
    )

    ax[0, 0].set_title("Position")

    # -------------------- 速度 --------------------
    ax[0, 1].plot(
        time,
        pid_data["velocity"],
        label="PID",
    )

    ax[0, 1].plot(
        time,
        lqr_data["velocity"],
        label="LQR",
    )

    ax[0, 1].axhline(
        0,
        linestyle="--",
    )

    ax[0, 1].set_title("Velocity")

    # -------------------- 控制输入 --------------------
    ax[1, 0].plot(
        time,
        pid_data["control"],
        label="PID",
    )

    ax[1, 0].plot(
        time,
        lqr_data["control"],
        label="LQR",
    )

    ax[1, 0].axhline(
        lqr_data["u_ref"],
        linestyle="--",
        label="LQR u_ref",
    )

    ax[1, 0].set_title("Control Input")

    # -------------------- 传感器误差 --------------------
    ax[1, 1].plot(
        time,
        pid_data["sensor_error"],
        label="PID",
    )

    ax[1, 1].plot(
        time,
        lqr_data["sensor_error"],
        label="LQR",
    )

    ax[1, 1].set_title(
        "Position Measurement Error"
    )

    # 公共设置
    for a in ax.flat:

        a.axvline(
            disturbance_time,
            linestyle=":",
            label="Disturbance",
        )

        a.set_xlabel("Time (s)")
        a.grid()
        a.legend()

    fig.suptitle(
        f"PID vs LQR - Reference = {reference}"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()