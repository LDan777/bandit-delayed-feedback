import numpy as np
import matplotlib.pyplot as plt
from algorithms import DelayedEXP3, calculate_ergodic_average

T = 20000
K = 3

# 零和博弈矩阵 (石头剪刀布变体)
U = np.array([[0.5, 0.2, 0.9], [0.8, 0.5, 0.1], [0.3, 0.7, 0.5]])
nash_row = np.array([1/3, 1/3, 1/3])  # 理论平衡点

# 论文 Theorem 3 条件：平方可积变步长 \eta_t = 1 / (t * log t) 
t_idx = np.arange(1, T + 1)
eta = 1.0 / (t_idx * np.log(t_idx + 1.5))

row_player = DelayedEXP3(K, eta)
col_player = DelayedEXP3(K, eta)

mailbox_row, mailbox_col = {}, {}
history_p = np.zeros((T, K))
history_q = np.zeros((T, K))

for t in range(1, T + 1):
    history_p[t-1] = row_player.p.copy()
    history_q[t-1] = col_player.p.copy()
    
    a_row = row_player.select_arm()
    a_col = col_player.select_arm()
    
    loss_row = U[a_row, a_col]
    loss_col = 1.0 - U[a_row, a_col]
    
    # 模拟超线性恶劣延迟 
    d_t = int(t * np.log(t + 1) * 0.1)
    
    mailbox_row.setdefault(t + d_t, []).append((t-1, a_row, loss_row))
    mailbox_col.setdefault(t + d_t, []).append((t-1, a_col, loss_col))
    
    row_player.receive_feedback(mailbox_row.get(t, []), history_p)
    col_player.receive_feedback(mailbox_col.get(t, []), history_q)

# 计算论文核心：遍历平均策略收敛轨迹 [cite: 235, 256]
ergodic_p = calculate_ergodic_average(history_p, eta)
distances = np.sum(np.abs(ergodic_p - nash_row), axis=1)

plt.figure(figsize=(8, 4))
plt.plot(distances, color='blue', label=r'L1 Distance to Nash Equilibrium')
plt.title('Case 3: Strategy Convergence under Super-Linear Delays')
plt.xlabel('Time Step (t)')
plt.ylabel('Distance')
plt.grid(True)
plt.legend()
plt.show()