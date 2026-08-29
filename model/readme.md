# Car 二阶受控对象

`car.py` 提供一个经典二阶受控对象，用于后续 PID、状态反馈、LQR、MPC 等控制算法实验。

---

## 1. 系统模型

采用经典二阶系统：

$$
\ddot{x}+2\zeta\omega_n\dot{x}+\omega_n^2x=K_u u
$$

其中：

- $x$：位置
- $\dot{x}$：速度
- $\ddot{x}$：加速度
- $u$：控制输入
- $\omega_n$：自然频率
- $\zeta$：阻尼比
- $K_u$：输入增益

默认参数：

$$
\omega_n=1,\qquad
\zeta=0.5,\qquad
K_u=1
$$

因此默认模型为：

$$
\ddot{x}+\dot{x}+x=u
$$

该系统是一个典型的欠阻尼二阶系统。

---

## 2. 状态定义

定义状态变量：

$$
x_1=x,\qquad x_2=\dot{x}
$$

状态向量：

$$
X=
\begin{bmatrix}
x_1\\
x_2
\end{bmatrix}
$$

因此：

$$
\dot{x}_1=x_2
$$

$$
\dot{x}_2=-\omega_n^2x_1-2\zeta\omega_nx_2+K_u u
$$

---

## 3. 状态空间模型

系统写成：

$$
\dot{X}=AX+Bu
$$

$$
y=CX+Du
$$

其中：

$$
A=
\begin{bmatrix}
0 & 1\\
-\omega_n^2 & -2\zeta\omega_n
\end{bmatrix}
$$

$$
B=
\begin{bmatrix}
0\\
K_u
\end{bmatrix}
$$

$$
C=
\begin{bmatrix}
1 & 0
\end{bmatrix},
\qquad
D=0
$$

默认参数下：

$$
A=
\begin{bmatrix}
0 & 1\\
-1 & -1
\end{bmatrix},
\qquad
B=
\begin{bmatrix}
0\\
1
\end{bmatrix}
$$

---

## 4. 推荐项目结构

```text
最优控制/
│
├── model/
│   ├── car.py
│   └── README.md
│
├── controller/
│   ├── pid.py
│   ├── lqr.py
│   └── mpc.py
│
└── main.py
```

`car.py` 只负责描述受控对象，控制算法单独放在 `controller/` 中。

整体控制流程：

```text
读取状态
   ↓
控制器计算 u
   ↓
car.step(u)
   ↓
更新系统状态
```

---

## 5. 创建 Car 对象

```python
from model.car import Car

car = Car(
    wn=1.0,
    zeta=0.5,
    gain=1.0,
    dt=0.01,
    x0=[1.0, 0.0],
    u_min=None,
    u_max=None,
)
```

参数说明：

| 参数 | 说明 |
|---|---|
| `wn` | 自然频率 $\omega_n$ |
| `zeta` | 阻尼比 $\zeta$ |
| `gain` | 控制输入增益 $K_u$ |
| `dt` | 仿真步长 |
| `x0` | 初始状态 `[位置, 速度]` |
| `u_min` | 控制输入下限 |
| `u_max` | 控制输入上限 |

---

## 6. 常用属性

### 当前状态

```python
car.state
```

对应：

$$
X=
\begin{bmatrix}
x\\
\dot{x}
\end{bmatrix}
$$

### 位置

```python
car.position
```

### 速度

```python
car.velocity
```

### 当前时间

```python
car.time
```

### 状态空间矩阵

```python
car.A
car.B
car.C
car.D
```

这些矩阵后续可直接用于 LQR、MPC 等算法。

---

## 7. 主要方法

### `step(u)`

让系统在控制输入 $u$ 下运行一个仿真步长：

```python
state = car.step(u)
```

内部采用 RK4 四阶 Runge-Kutta 数值积分。

### `dynamics(state, u)`

计算：

$$
\dot{X}=AX+Bu
$$

代码：

```python
dx = car.dynamics(state, u)
```

### `reset()`

恢复初始状态：

```python
car.reset()
```

也可以重新指定状态：

```python
car.reset([2.0, 0.0])
```

### `output()`

输出方程：

$$
y=CX+Du
$$

代码：

```python
y = car.output()
```

### `info()`

```python
car.info()
```

打印系统参数和状态空间矩阵。

---

## 8. 自由响应仿真

初始状态设为：

$$
X(0)=
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

即：

$$
x(0)=1,\qquad \dot{x}(0)=0
$$

控制输入为：

$$
u=0
$$

测试代码：

```python
import matplotlib.pyplot as plt

from model.car import Car

car = Car(
    wn=1.0,
    zeta=0.5,
    dt=0.01,
    x0=[1.0, 0.0]
)

T = 10.0

time_data = []
position_data = []
velocity_data = []

while car.time < T:
    u = 0.0
    car.step(u)

    time_data.append(car.time)
    position_data.append(car.position)
    velocity_data.append(car.velocity)

plt.plot(time_data, position_data, label="Position")
plt.plot(time_data, velocity_data, label="Velocity")
plt.xlabel("Time (s)")
plt.ylabel("State")
plt.grid()
plt.legend()
plt.show()
```

此时可以观察经典欠阻尼二阶系统的自由响应。

---

## 9. 后续控制器统一接口

所有控制算法都使用相同的基本结构：

```python
while car.time < T:
    x = car.state
    u = controller(x)
    car.step(u)
```

例如状态反馈：

$$
u=-KX
$$

代码：

```python
u = -K @ car.state
```

后续可以在同一受控对象上依次实验：

- PID
- 状态反馈
- 极点配置
- LQR
- 离散 LQR
- QP
- MPC
- 状态观测器
- LQG
- 非线性最优控制

---

## 10. 设计原则

`Car` 类只描述受控对象，不包含具体控制算法。

这样可以使用同一个模型公平比较不同控制方法，例如：

- 稳定性
- 上升时间
- 超调量
- 调节时间
- 控制输入大小
- 控制能量
- 抗扰动能力
- 约束处理能力

---

## 11. VS Code 数学公式语法

VS Code Markdown 预览中建议使用：

行内公式：

```markdown
$x$、$\dot{x}$、$\omega_n$
```

独立公式：

```markdown
$$
\ddot{x}+\dot{x}+x=u
$$
```

不要使用下面这种行内写法：

```markdown
\(x\)
```

因为 VS Code 内置 Markdown 预览对该写法的支持并不一致。
