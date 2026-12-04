"""
Q-Learning Adaptive Operator Selection (AOS)

Uses Reinforcement Learning to dynamically select the best operator
combination at each stage of the evolutionary search.

State: (generation_progress, diversity, improvement_rate, gap_from_lb)
Actions: Choose crossover and mutation operator
Reward: Improvement in hypervolume
"""

import random
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict


class QLearningAOS:
    """
    Compact-State Q-Learning + UCB Adaptive Operator Selection for NSGA-II.

    Compact 9-state representation avoids Q-table sparsity during bounded runs:
        - search_phase: early / mid / late (3 levels)
        - progress_regime: improving / moderate / stagnant (3 levels)

    Actions: 3 crossovers (PMX, OX, TLAX) x 4 mutations (swap, block_swap, W-ACM, insertion) = 12 pairs.
    Uses UCB-augmented Q-value selection so every operator is explored early and
    the highest-reward domain operators are exploited adaptively by search phase.
    """

    CROSSOVER_OPS = ["pmx", "ox", "lax"]
    MUTATION_OPS = ["swap", "block_swap", "acm", "insertion"]

    def __init__(self,
                 learning_rate: float = 0.25,
                 discount_factor: float = 0.85,
                 epsilon: float = 0.20,
                 epsilon_decay: float = 0.985,
                 min_epsilon: float = 0.05,
                 ucb_c: float = 0.35):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.ucb_c = ucb_c

        # Build action space (12 operator pairs)
        self.actions = [(cx, mut) for cx in self.CROSSOVER_OPS
                        for mut in self.MUTATION_OPS]
        self.num_actions = len(self.actions)

        # Compact Q-table & per-(state, action) pull counts for UCB
        self.q_table: Dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(self.num_actions)
        )
        self.sa_counts: Dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(self.num_actions)
        )

        # Statistics tracking
        self.action_counts = defaultdict(int)
        self.action_rewards = defaultdict(list)
        self.history: List[Dict] = []
        self.generation_operator_log: List[Dict] = []

    def _discretize_state(self, generation: int, max_generation: int,
                          diversity: float, improvement_rate: float,
                          quality_gap: float) -> str:
        """Compact 9-state discretization: (phase in 3) x (regime in 3)."""
        progress = generation / max(1, max_generation)
        if progress < 0.33:
            phase = "early"
        elif progress < 0.67:
            phase = "mid"
        else:
            phase = "late"

        if improvement_rate > 0.01:
            regime = "improving"
        elif diversity > 0.15 or improvement_rate > 0.0:
            regime = "moderate"
        else:
            regime = "stagnant"

        return f"{phase}_{regime}"

    def select_action(self, generation: int, max_generation: int,
                      diversity: float, improvement_rate: float,
                      quality_gap: float) -> Tuple[str, str, int]:
        """Select (crossover, mutation) using epsilon-greedy + UCB Q-values."""
        state = self._discretize_state(generation, max_generation,
                                       diversity, improvement_rate, quality_gap)

        if random.random() < self.epsilon:
            action_idx = random.randint(0, self.num_actions - 1)
        else:
            q_vals = self.q_table[state]
            counts = self.sa_counts[state]
            total = float(np.sum(counts)) + 1.0
            ucb_bonus = self.ucb_c * np.sqrt(np.log(total + 1.0) / (counts + 1.0))
            scores = q_vals + ucb_bonus
            # Break ties randomly
            max_s = np.max(scores)
            best_idxs = [i for i, v in enumerate(scores) if v >= max_s - 1e-9]
            action_idx = random.choice(best_idxs)

        self.sa_counts[state][action_idx] += 1
        cx_op, mut_op = self.actions[action_idx]
        self.action_counts[(cx_op, mut_op)] += 1

        return cx_op, mut_op, action_idx

    def update(self, state_info: Tuple, action_idx: int,
               reward: float, next_state_info: Tuple):
        """
        Update Q-table with (state, action, reward, next_state).

        state_info: (generation, max_gen, diversity, imp_rate, gap)
        """
        state = self._discretize_state(*state_info)
        next_state = self._discretize_state(*next_state_info)

        q_values = self.q_table[state]
        next_q = self.q_table[next_state]

        # Q-learning update
        q_values[action_idx] = q_values[action_idx] + self.lr * (
            reward + self.gamma * np.max(next_q) - q_values[action_idx]
        )

        # Decay epsilon
        self.epsilon = max(self.min_epsilon,
                           self.epsilon * self.epsilon_decay)

        # Record
        cx_op, mut_op = self.actions[action_idx]
        self.action_rewards[(cx_op, mut_op)].append(reward)
        self.history.append({
            "state": state,
            "action": (cx_op, mut_op),
            "reward": reward,
            "epsilon": self.epsilon
        })
        # Log per-generation operator selection
        gen = state_info[0] if state_info else len(self.generation_operator_log)
        self.generation_operator_log.append({
            "gen": gen,
            "cx_op": cx_op,
            "mut_op": mut_op,
            "reward": float(reward),
        })

    def get_stats(self) -> Dict:
        """Return statistics about operator usage and performance."""
        stats = {}
        for action_key in self.actions:
            cx, mut = action_key
            key = f"{cx}+{mut}"
            stats[key] = {
                "count": self.action_counts[action_key],
                "avg_reward": float(np.mean(self.action_rewards[action_key]))
                if self.action_rewards[action_key] else 0.0,
                "total_reward": float(np.sum(self.action_rewards[action_key]))
                if self.action_rewards[action_key] else 0.0,
            }

        # Best operator combination
        if self.action_rewards:
            best_key = max(self.action_rewards.keys(),
                           key=lambda k: np.mean(self.action_rewards[k])
                           if self.action_rewards[k] else 0)
            stats["best_operator"] = f"{best_key[0]}+{best_key[1]}"
        else:
            stats["best_operator"] = "none"

        stats["total_actions"] = sum(self.action_counts.values())
        stats["final_epsilon"] = self.epsilon
        stats["num_states_visited"] = len(self.q_table)

        # Per-generation operator frequency log
        stats["operator_frequency_log"] = self.generation_operator_log

        return stats
