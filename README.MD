# Curriculum Learning for Atari Breakout

Ishaan Patel and Jake Grier

CS/DS 541 Deep Learning Final Project, Worcester Polytechnic Institute

[Read the full report](report/report.pdf)

Training deep reinforcement learning agents in complex environments is sample-inefficient, particularly in sparse-reward settings such as Atari Breakout. We investigate whether curriculum learning, structuring training to progress from easier to harder tasks, improves agent performance and sample efficiency compared to hard-only training.

Our results show that easy-only training produces the strongest paddle-control policies (mean score of 39.56 on hard difficulty), outperforming hard-only training (31.71) despite never training on hard difficulty.

## Agent Demo

![Easy-only DQN agent playing Atari Breakout on hard difficulty](assets/easy-on-hard.gif)

The Easy-only agent scores 9 points in this 10-second clip on hard difficulty. The agent was trained exclusively on easy difficulty for 2.5 million steps.

## Method

Atari Breakout features an easy mode with a standard paddle size and a hard mode with a half-size paddle. The agent starts training on the easy mode and transitions to the hard mode partway through the training process. Additionally, we evaluate a reverse curriculum, training on hard and transitioning to easy, to assess whether training on harder scenarios early develops more effective strategies than easy-only training.

The observation space of the Atari Breakout environment in Gymnasium consists of 210x160 RGB images, which are preprocessed by converting them to 84x84 grayscale images. The agent uses a Deep Q-Network (DQN) with the same architecture as Mnih et al. (2015). The network takes consecutive four stacked frames as input, and the final layer outputs the predicted Q-values for each action in the environment.

The DQNs were trained using transitions from an experience replay buffer of the past 1,000,000 transitions. The network learned using an ADAM optimizer, a batch size of 32, a learning rate of 0.0001, and a discount factor of 0.99. During training, the agent selected actions using an epsilon-greedy strategy, with epsilon linearly decaying from 1.0 to 0.1 over the first 40% of training.

## Results

### 50-50 Curriculum

Each model was trained across 2.5 million steps, with the curriculum-based models transferring difficulties halfway through training. To ensure consistency, the curriculum and reverse-curriculum models were initialized with the halfway-training parameters of the Easy-only and Hard-only models, respectively.

Mean scores and standard deviations over 500 episodes (Tables 1 and 2 in the report).

| Test difficulty | Training condition | Mean score | Standard deviation |
| --- | --- | ---: | ---: |
| Hard | Hard-only | 31.714 | 10.7642 |
| Hard | Curriculum (Easy → Hard) | 31.168 | 10.1157 |
| Hard | Easy-only (Zero-shot transfer) | **39.56** | 15.0051 |
| Easy | Easy-only | **58.948** | 18.6831 |
| Easy | Reverse curriculum (Hard → Easy) | 55.582 | 25.3838 |
| Easy | Hard-only (Zero-shot transfer) | 36.028 | 13.2561 |

The Hard-only and Curriculum agents performed similarly, and neither approach reached proficiency. The Easy-only agent also reached proficiency at 41% through training, while the reverse-curriculum agent reached proficiency much later, at 71%.

### 80-20 Curriculum

In a second experiment, we trained a new Easy-only agent and transitioned the curriculum agent to hard difficulty at 80% of training. We also tested the original reverse-curriculum model on the hard difficulty.

Mean scores evaluated on hard difficulty for transfer and curriculum conditions over 500 episodes (Table 3 in the report).

| Training condition | Mean score | Standard deviation |
| --- | ---: | ---: |
| Easy-only (Zero-shot transfer) | 28.85 | 16.11 |
| 80-20 curriculum (Easy → Hard) | 34.75 | 17.93 |
| Reverse curriculum (Hard → Easy) | 36.44 | — |

The new easy-only agent scored lower than in the first experiment. However, we were able to improve upon this score with the 80-20 curriculum, suggesting the curriculum approach yields meaningful higher performance on hard difficulty (t = -5.47, p < 0.001).

A key limitation of this work is the computational budget. As a result, our conclusions are limited to early-to-mid training behavior, and it is possible that performance differences between conditions would change.

## Setup

From the root directory, install the requirements in a virtual environment.

```bash
python -m pip install -r requirements.txt
```

All hyperparameters for the environment, agent, and training loop are defined in [config.yaml](config.yaml).
## Training

Each experiment can be run independently. For curriculum and reverse curriculum, `--split` specifies the proportion of training spent on the initial difficulty and defaults to `0.5`.

| Experiment | Command |
| --- | --- |
| Easy-only | `python src/main.py --experiment easy` |
| Hard-only | `python src/main.py --experiment hard` |
| 50-50 curriculum | `python src/main.py --experiment curriculum` |
| 50-50 reverse curriculum | `python src/main.py --experiment reverse` |
| 80-20 curriculum | `python src/main.py --experiment curriculum --split 0.8` |
| 80-20 reverse curriculum | `python src/main.py --experiment reverse --split 0.8` |

Models are saved in `checkpoints/`. The Easy-only and Hard-only models are saved halfway through training and after training is completed. For curriculum-based models, the weights from the first stage are used to initialize a new agent with an empty replay buffer and a new optimizer.

To use the same halfway-training parameters as the baselines, first train the Easy-only and Hard-only models, then run the following commands.

```bash
python src/main.py --experiment curriculum --checkpoint checkpoints/easy_only_half.pth
python src/main.py --experiment reverse --checkpoint checkpoints/hard_only_half.pth
```

Providing a checkpoint skips the first stage. The checkpoint should correspond to the initial difficulty and the number of steps specified by the split. For example, the 80-20 curriculum requires weights from 2,000,000 steps when training across 2.5 million steps.

Performance can be monitored in TensorBoard.

```bash
tensorboard --logdir logs/
```

## Evaluation

To evaluate zero-shot transfer from easy to hard, test the Easy-only model on hard difficulty over 500 episodes.

```bash
python src/test.py --model_path checkpoints/easy_only_final.pth --difficulty 1 --test_episodes 500
```

To evaluate the 80-20 curriculum on the same difficulty, run the following command.

```bash
python src/test.py --model_path checkpoints/curriculum_80_20_final.pth --difficulty 1 --test_episodes 500
```

The script prints the mean and standard deviation of the episode rewards. Use `--difficulty 0` for easy or `--difficulty 1` for hard. By default, the agent is tested on easy difficulty over 100 episodes. Add `--render` to watch the agent play. Both training and evaluation accept `--config_path` to use a different configuration file.
