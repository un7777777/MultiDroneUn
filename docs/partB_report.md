# PART B 报告

## 问题 1：MDP 定义
- **状态空间** $\mathcal{S}$：所有无人机的组合位置与到达标记，记为 $s = (\mathbf{p}_1, r_1, \dots, \mathbf{p}_N, r_N)$，其中 $\mathbf{p}_i \in \{0,\dots,n_x-1\} \times \{0,\dots,n_y-1\} \times \{0,\dots,n_z-1\}$ 为第 $i$ 架无人机所在网格，$r_i \in \{0,1\}$ 表示是否已经到达各自目标。
- **动作空间** $\mathcal{A}$：联合动作 $a = (a_1, \dots, a_N)$。每个 $a_i$ 表示无人机选择的 26（或 8）邻域之一。实现中将 $a$ 编码为 $[0, A^N-1]$ 的整数，$A$ 为单机动作数。
- **状态转移** $T(s' \mid s, a)$：由已知的 $T_{known}$ 给出，先按当前无人机到最近障碍的距离计算成功率 $p_{\text{succ}} = d/(d+\alpha)$，成功时执行 $a_i$，失败时在其余有效动作中均匀采样。若越界或撞上障碍则保持原位并产生碰撞信号。任意无人机与障碍或互相占据同一单元均视为终止。
- **奖励函数** $R(s, a, s')$：每步惩罚 $c_{step}$ 乘以无人机数量；若与障碍或其他无人机碰撞，奖励中叠加 $c_{collision}$；当无人机首次到达目标时获得 $r_{goal}$。
- **折扣因子** $\gamma$：由配置给定，满足 $0 < \gamma \le 1$。
- **初始分布** $\rho(s)$：所有无人机各自的起始位置与 $r_i=0$。

## 问题 2：近似在线 MDP 求解算法伪代码
下述伪代码描述了结合进行式扩展（progressive widening）的 MCTS：

```pseudo
function PLAN(state, time_limit):
    root ← get_or_create_node(state)
    start ← current_time()
    while current_time() - start < time_limit do
        node ← root; sim_state ← state; trajectory ← []
        # Selection
        while node not terminal:
            if node.child_count < PW_LIMIT(node.visits):
                break
            child ← argmax_{child} UCB(child, exploration_c)
            sim_state, reward, terminal ← GENERATIVE_MODEL(sim_state, child.action)
            trajectory.append((child, reward))
            node ← child.node
            if terminal: node.terminal ← True; break
        # Expansion
        if not node.terminal:
            action ← SAMPLE_ACTION(sim_state, node.children)
            next_state, reward, terminal ← GENERATIVE_MODEL(sim_state, action)
            child_node ← get_or_create_node(next_state)
            node.children[action] ← child_node
            trajectory.append((child_node, reward))
            sim_state ← next_state; node ← child_node
            if terminal: node.terminal ← True
        # Simulation
        rollout_reward ← 0
        if not terminal:
            rollout_reward ← ROLLOUT(sim_state)
        # Backpropagation
        total ← rollout_reward
        for (child_node, reward) in reverse(trajectory):
            total ← reward + γ · total
            child_node.value_sum += total
            child_node.visits += 1
        root.visits += 1
    return argmax_{child ∈ root.children} child.visits
```
其中 `PW_LIMIT(v) = max(1, ⌊k · v^α⌋)` 控制进行式扩展，`SAMPLE_ACTION` 以朝目标的启发式和随机扰动生成候选动作，`ROLLOUT` 使用同样启发式进行有限深度随机模拟。

## 问题 3：实现与实验
- 代码实现：`mcts_planner.py` 中给出了进行式扩展 MCTS 规划器，实现 Selection/Expansion/Simulation/Backpropagation 各阶段逻辑，并以 `run_mcts.py` 作为运行脚本。
- 使用方法：`python run_mcts.py --config example_config.yaml --plan_time 1.0`。
- 关键特性：
  1. 仅使用 `MultiDroneUnc` 提供的 `reset`、`simulate`、`step` 等接口，符合在线求解要求。
  2. 通过启发式动作采样与进宽策略控制分支数，适应多无人机高维动作空间。
  3. 支持状态树复用，能在 2 分钟内完成多轮迭代。
- 评估建议：分别对“场景 1 / 场景 2”运行上述脚本，并记录成功率与回报，演示期间可设置 `--plan_time` 在 1-2 分钟之间调节性能。
