import numpy as np

class DelayedEXP3:
    def __init__(self, K, eta_sequence):
        """
        K: 动作数量
        eta_sequence: 步长序列（可以是固定的，也可以是随时间递减的）
        """
        self.K = K
        self.eta_sequence = eta_sequence
        self.cum_losses = np.zeros(K)  # \tilde{L}_t
        self.p = np.ones(K) / K        # 初始概率均分
        
    def select_arm(self):
        """根据当前概率分布随机抽签"""
        return np.random.choice(self.K, p=self.p)
    
    def receive_feedback(self, feedbacks, history_p=None):
        """
        通用反馈接收机制 (对应论文算法1)
        增加了数值截断（Clipping）防止对照组在固定大步长下指数爆炸
        """
        for s, a_s, l_s in feedbacks:
            p_s = history_p[s][a_s] if history_p is not None else self.p[a_s]
            estimated_loss = l_s / p_s
            self.cum_losses[a_s] += self.eta_sequence[s] * estimated_loss
            
        # 1. 数值稳健性第一防线：常规平移
        shift_losses = self.cum_losses - np.max(self.cum_losses)
        
        # 2. 数值稳健性第二防线：值域裁剪 (Clipping)
        # 如果损失差值超过 500，np.exp(-shift_losses) 就会非常危险
        # 将其截断在 [-500, 500] 之间，既不影响极小概率的相对趋势，又能绝对免疫 NaN
        shift_losses = np.clip(shift_losses, -500, 500)
            
        # 3. 计算指数并安全归一化
        exp_losses = np.exp(-shift_losses)
        
        # 防止分母意外为 0 导致 divide by zero
        sum_exp = np.sum(exp_losses) 
        if sum_exp == 0 or np.isnan(sum_exp):
            self.p = np.ones(self.K) / self.K  # 退化为均匀分布
        else:
            self.p = exp_losses / sum_exp


class AdaptiveDelayedEXP3:
    """方法二：翻倍自适应机制 (对应论文算法2)"""
    def __init__(self, K):
        self.K = K
        self.cum_losses = np.zeros(K)
        self.p = np.ones(K) / K
        self.epoch = 0
        
    def select_arm(self):
        return np.random.choice(self.K, p=self.p)
    
    def update_weights(self, feedbacks, current_epoch):
        """更新当前时代的权重，丢弃旧时代的反馈"""
        self.epoch = current_epoch
        # 计算当前 Epoch 的动态步长 \eta_e = sqrt(ln K / 2^e)
        eta_e = np.sqrt(np.log(self.K) / (2**self.epoch))
        
        for s, a_s, l_s in feedbacks:
            estimated_loss = l_s / self.p[a_s]
            self.cum_losses[a_s] += eta_e * estimated_loss
            
        shift_losses = self.cum_losses - np.max(self.cum_losses)
        self.p = np.exp(-shift_losses) / np.sum(np.exp(-shift_losses)) 


def calculate_ergodic_average(history_p, eta_sequence):
    """计算策略的遍历历史加权平均值 (对应论文定义3) """
    T, K = history_p.shape
    ergodic_avg = np.zeros((T, K))
    cum_eta_p = np.zeros(K)
    cum_eta = 0.0
    for t in range(T):
        cum_eta_p += eta_sequence[t] * history_p[t]
        cum_eta += eta_sequence[t]
        ergodic_avg[t] = cum_eta_p / cum_eta
    return ergodic_avg