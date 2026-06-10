import numpy as np
import matplotlib.pyplot as plt
from algorithms import DelayedEXP3

T = 10000
K = 3
D = K  # 固定的延迟大小 

# 1. 论文定理1的完美固定步长配置 (假设我们开天眼预知了总延迟 T*D)
perfect_eta = np.sqrt(np.log(K) / (K * T + T * D))
eta_seq = np.full(T, perfect_eta)

player = DelayedEXP3(K, eta_seq)
mailbox = {}

# 模拟一个恶意对手：动作0前后期损失反转
def get_adversary_loss(t, K):
    loss = np.ones(K)
    if t < T // 2:
        loss[0] = 0.1  # 前期动作0巨好
    else:
        loss[0] = 0.9  # 后期动作0坑人
        loss[1] = 0.2  # 后期动作1变好
    return loss

total_algo_loss = 0
algo_loss_history = []
oracle_losses = np.zeros(K)

for t in range(1, T + 1):
    loss_vector = get_adversary_loss(t, K)
    oracle_losses += loss_vector  # 累加用于计算事后诸葛亮的最优固定动作
    
    a_t = player.select_arm()
    actual_loss = loss_vector[a_t]
    total_algo_loss += actual_loss
    algo_loss_history.append(total_algo_loss)
    
    # 塞入延迟信箱，t+D 轮送达
    mailbox.setdefault(t + D, []).append((t-1, a_t, actual_loss))
    
    # 接收送达的反馈
    feedbacks = mailbox.get(t, [])
    player.receive_feedback(feedbacks)

# 计算论文中的期望遗憾值 (算法总损失 - 事后最优单动作损失)
best_single_loss = np.min(oracle_losses)
regret = np.array(algo_loss_history) - (best_single_loss * np.arange(1, T + 1) / T)

plt.figure(figsize=(8, 4))
plt.plot(regret, color='green', label='Expected Regret')
plt.title('Case 1: Sublinear Regret under Bounded Delay (No-Regret)')
plt.xlabel('Time Step (t)')
plt.ylabel('Cumulative Regret')
plt.grid(True)
plt.legend()
plt.show()