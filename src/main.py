import argparse
from decimal import Decimal, InvalidOperation
import yaml
import os
from train import create_env, train_DQN
from agent import DQNAgent
from colorama import init, Fore, Style

#colorama init
init()

#First and second difficulty (0 for easy, 1 for hard)
experiments = {
    "easy": (0, None),
    "hard": (1, None),
    "curriculum": (0, 1),
    "reverse": (1, 0),
}


def run_experiment(config_path, experiment, split, checkpoint):
    # --------------SETUP --------------
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    training_config = config["training"]
    agent_config = config["agent"]
    env_config = config["env"]

    total_steps = training_config["steps"]
    success_thresh = training_config["success_thresh"]
    window_size = training_config["moving_avg_reward_window"]
    eval_interval = max(1, total_steps // training_config["num_checkpoints"])
    eval_episodes = training_config["eval_episodes"]

    os.makedirs("checkpoints", exist_ok=True)

    def train_stage(difficulty, name, num_steps, start_step=0, weights=None, save_halfway=False):
        color = Fore.GREEN if difficulty == 0 else Fore.RED
        print(color + f"Training {name} for {num_steps} steps" + Style.RESET_ALL)
        env = create_env(env_config, difficulty)
        agent = DQNAgent(env.action_space, agent_config, total_steps)
        if weights:
            agent.load_model(weights, start_step=start_step)
        train_DQN(agent, num_steps, start_step, env, name, window_size, success_thresh,
                  save_halfway=save_halfway, env_config=env_config, difficulty=difficulty,
                  eval_interval=eval_interval, eval_episodes=eval_episodes)

    first, second = experiments[experiment]
    if second is None:
        train_stage(first, f"{experiment}_only", total_steps, save_halfway=True)
        return

    first_steps = int(total_steps * split)
    if not 0 < first_steps < total_steps:
        raise ValueError("Each curriculum stage needs at least one training step.")

    percent = split * 100
    name = f"{experiment}_{percent.normalize():f}_{(100 - percent).normalize():f}"

    #Skip the first stage if its weights were supplied
    if checkpoint is None:
        train_stage(first, f"{name}_stage1", first_steps)
        checkpoint = f"checkpoints/{name}_stage1_final.pth"

    train_stage(second, name, total_steps - first_steps, start_step=first_steps, weights=checkpoint)

def main():
    parser = argparse.ArgumentParser(description="Train one Breakout DQN experiment.")
    parser.add_argument("--experiment", choices=experiments, required=True,
                        help="curriculum trains easy then hard, reverse trains hard then easy")
    parser.add_argument("--config_path", default="config.yaml")
    parser.add_argument("--split", help="Fraction spent on the first difficulty (default 0.5)")
    parser.add_argument("--checkpoint", help="First-stage weights at the selected split, skipping stage one")
    args = parser.parse_args()

    if args.experiment in ("easy", "hard") and (args.split is not None or args.checkpoint is not None):
        parser.error("--split and --checkpoint require curriculum or reverse")
    try:
        args.split = Decimal("0.5" if args.split is None else args.split)
    except InvalidOperation:
        parser.error("--split must be a number")
    if not args.split.is_finite() or not 0 < args.split < 1:
        parser.error("--split must be between 0 and 1, exclusive")
    if args.checkpoint is not None and not os.path.isfile(args.checkpoint):
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    run_experiment(args.config_path, args.experiment, args.split, args.checkpoint)

if __name__ == "__main__":
    main()
