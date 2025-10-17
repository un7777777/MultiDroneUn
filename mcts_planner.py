"""蒙特卡洛树搜索（MCTS）在线规划器。

该实现遵循 Part B 要求，仅依赖 MultiDroneUnc 暴露的接口。
"""
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from multi_drone import MultiDroneUnc


def _make_action_vectors(change_altitude: bool) -> np.ndarray:
    """根据是否允许变高度生成每架无人机的动作向量。"""
    if change_altitude:
        return np.array(
            [
                [dx, dy, dz]
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                if not (dx == 0 and dy == 0 and dz == 0)
            ],
            dtype=np.int32,
        )
    return np.array(
        [
            [dx, dy, 0]
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0)
        ],
        dtype=np.int32,
    )


def _encode_joint_action(per_agent_actions: np.ndarray, num_per_agent: int) -> int:
    base = 1
    out = 0
    for a in per_agent_actions:
        out += int(a) * base
        base *= num_per_agent
    return out


def _state_to_key(state: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(v) for v in state.flatten())


@dataclass
class MCTSChild:
    action: int
    node: "MCTSNode"


@dataclass
class MCTSNode:
    state: np.ndarray
    terminal: bool
    value_sum: float = 0.0
    visits: int = 0
    children: Dict[int, MCTSChild] = field(default_factory=dict)

    def best_child(self, c_ucb: float) -> MCTSChild:
        assert self.children, "No children to select from"
        log_visits = math.log(self.visits + 1e-9)
        best_score = -float("inf")
        best_child: Optional[MCTSChild] = None
        for child in self.children.values():
            q = child.node.value_sum / max(child.node.visits, 1)
            u = c_ucb * math.sqrt(log_visits / (child.node.visits + 1e-9))
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child
        assert best_child is not None
        return best_child


class MCTSPlanner:
    """使用进行式扩展的 MCTS 在线规划器。"""

    def __init__(
        self,
        env: MultiDroneUnc,
        exploration_c: float = 1.5,
        rollout_depth: int = 20,
        pw_k: float = 2.0,
        pw_alpha: float = 0.5,
    ) -> None:
        self.env = env
        self.cfg = env.get_config()
        self.exploration_c = exploration_c
        self.rollout_depth = rollout_depth
        self.pw_k = pw_k
        self.pw_alpha = pw_alpha

        self.action_vectors = _make_action_vectors(self.cfg.change_altitude)
        self.num_per_agent = self.action_vectors.shape[0]
        self.discount = self.cfg.discount_factor

        self.tree: Dict[Tuple[int, ...], MCTSNode] = {}

    def _get_node(self, state: np.ndarray, terminal: bool) -> MCTSNode:
        key = _state_to_key(state)
        if key not in self.tree:
            self.tree[key] = MCTSNode(state=state.copy(), terminal=terminal)
        return self.tree[key]

    def _progressive_widening_limit(self, node: MCTSNode) -> int:
        if node.visits == 0:
            return 1
        return max(1, int(self.pw_k * (node.visits ** self.pw_alpha)))

    def _sample_joint_action(self, state: np.ndarray, tried: Optional[Dict[int, MCTSChild]] = None) -> int:
        """带有启发的联合动作采样。"""
        tried = tried or {}
        num_agents = state.shape[0]
        goals = self.env.goals if hasattr(self.env, "goals") else np.array(self.cfg.goal_positions, dtype=np.int32)
        grid_size = np.array(self.cfg.grid_size, dtype=np.int32)

        per_agent_choices: List[int] = []
        for agent in range(num_agents):
            reached = bool(state[agent, 3])
            if reached:
                per_agent_choices.append(0)
                continue

            pos = state[agent, :3]
            goal = goals[agent]

            best_idx = 0
            best_dist = float("inf")
            candidates: List[int] = []
            for idx, delta in enumerate(self.action_vectors):
                nxt = pos + delta
                if np.any(nxt < 0) or np.any(nxt >= grid_size):
                    continue
                dist = np.linalg.norm((goal - nxt).astype(float), ord=2)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
                candidates.append(idx)

            if not candidates:
                per_agent_choices.append(best_idx)
            else:
                if np.random.rand() < 0.7:
                    per_agent_choices.append(best_idx)
                else:
                    per_agent_choices.append(int(np.random.choice(candidates)))

        action = _encode_joint_action(np.array(per_agent_choices, dtype=np.int32), self.num_per_agent)

        if action in tried:
            num_agents = state.shape[0]
            for _ in range(10):
                agent = np.random.randint(num_agents)
                alt = int(np.random.randint(self.num_per_agent))
                per_agent_choices[agent] = alt
                action = _encode_joint_action(np.array(per_agent_choices, dtype=np.int32), self.num_per_agent)
                if action not in tried:
                    break
        return action

    def _rollout(self, state: np.ndarray) -> float:
        total = 0.0
        discount = 1.0
        current = state.copy()
        for _ in range(self.rollout_depth):
            action = self._sample_joint_action(current)
            next_state, reward, done, _ = self.env.simulate(current, action)
            total += discount * reward
            if done:
                break
            discount *= self.discount
            current = next_state
        return total

    def plan(self, current_state: np.ndarray, planning_time_per_step: float) -> int:
        start_time = time.time()
        root = self._get_node(current_state, terminal=False)
        root.state = current_state.copy()

        while time.time() - start_time < planning_time_per_step:
            node = root
            sim_state = current_state.copy()
            terminal = False
            trajectory: List[Tuple[MCTSChild, float]] = []

            while not node.terminal:
                max_children = self._progressive_widening_limit(node)
                if len(node.children) < max_children:
                    break
                child = node.best_child(self.exploration_c)
                next_state, reward, terminal, _ = self.env.simulate(sim_state, child.action)
                trajectory.append((child, reward))
                sim_state = next_state
                node = child.node
                if terminal:
                    node.terminal = True
                    node.state = sim_state.copy()
                    break

            if not node.terminal:
                action = self._sample_joint_action(sim_state, node.children)
                next_state, reward, terminal, _ = self.env.simulate(sim_state, action)
                child_node = self._get_node(next_state, terminal)
                node.children[action] = MCTSChild(action=action, node=child_node)
                trajectory.append((node.children[action], reward))
                sim_state = next_state
                if terminal:
                    child_node.terminal = True
                    child_node.state = sim_state.copy()
                node = child_node

            rollout_reward = 0.0
            if not terminal:
                rollout_reward = self._rollout(sim_state)

            total = rollout_reward
            for child, reward in reversed(trajectory):
                total = reward + self.discount * total
                child.node.value_sum += total
                child.node.visits += 1

            root.visits += 1

        if not root.children:
            return self._sample_joint_action(current_state)

        best_action = max(root.children.values(), key=lambda c: c.node.visits).action
        return best_action


__all__ = ["MCTSPlanner"]
