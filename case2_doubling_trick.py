import numpy as np
import matplotlib.pyplot as plt
from algorithms import AdaptiveDelayedEXP3

T = 10000
K = 3

player = AdaptiveDelayedEXP3(K)
mailbox = {}
history_losses = []

# 模拟一个波动的延迟：随着时间推移，快递员越来越慢
def get_dynamic_delay(t):
    return int(5 + np.sqrt(t))

total_sent = 0
total_received = 0
current_epoch = 0
cum_missing_report = 0

for t in range(1, T + 1):
    # 假设一个简单的环境损失
    loss_vector = np.random.uniform(0.1, 0.9, K)
    
    a_t = player.select_arm()
    actual_loss = loss_vector[a_t]
    
    # 模拟延迟送达
    d_t = get_dynamic_delay(t)
    mailbox.setdefault(t + d_t, []).append((t-1, a_t, actual_loss))
    total_sent += 1
    
    # 检查今天送达了多少反馈
    feedbacks_today = mailbox.get(t, [])
    total_received += len(feedbacks_today)
    
    # 论文算法2核心核心核心：计算当前还在路上的缺失样本数 m_t 
    m_t = total_sent - total_received
    cum_missing_report += m_t  # 累加 \sum m_tau
    
    # 论文公式19：如果缺失总数超过了 2^e 门槛，触发现代重置，时代更新！
    if cum_missing_report >= 2**current_epoch:
        current_epoch += 1
        # 清空算法内部累积的权重（算法2步骤4）
        player.cum_losses = np.zeros(K) 
        
    # 步骤5：更新权重，传入当前的 epoch 索引以自动调整 \eta_e 
    player.update_weights(feedbacks_today, current_epoch)

print(f"游戏结束！在完全没有预知的情况下，算法自动安全地跨越了 {current_epoch} 个时代。")