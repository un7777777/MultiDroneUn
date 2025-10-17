import argparse
from multi_drone import MultiDroneUnc
from mcts_planner import MCTSPlanner


def run(env: MultiDroneUnc, planner: MCTSPlanner, planning_time_per_step: float = 1.0):
    current_state = env.reset()
    num_steps = 0
    total_discounted_reward = 0.0
    history = []

    while True:
        action = planner.plan(current_state, planning_time_per_step)
        next_state, reward, done, info = env.step(action)
        total_discounted_reward += (env.get_config().discount_factor ** num_steps) * reward
        history.append((current_state, action, reward, next_state, done, info))
        current_state = next_state
        num_steps += 1
        if done or num_steps >= env.get_config().max_num_steps:
            break
    return total_discounted_reward, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="路径到环境配置文件")
    parser.add_argument("--plan_time", type=float, default=1.0, help="单步规划时间（秒）")
    args = parser.parse_args()

    env = MultiDroneUnc(args.config)
    planner = MCTSPlanner(env)
    total_discounted_reward, history = run(env, planner, planning_time_per_step=args.plan_time)
    print(f"success: {history[-1][5]['success'] if history else False}, Total discounted reward: {total_discounted_reward}")

    if hasattr(env, "show"):
        try:
            env.show()
        except Exception as exc:  # noqa: BLE001
            print(f"无法展示 3D 视图: {exc}")


if __name__ == "__main__":
    main()
