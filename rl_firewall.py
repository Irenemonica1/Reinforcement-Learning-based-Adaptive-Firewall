import csv
import json
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np


NUMERIC_COLUMNS = [
    "Duration",
    "Src Pt",
    "Dst Pt",
    "Packets",
    "Bytes",
    "Flows",
    "Tos",
]

CATEGORICAL_COLUMNS = ["Proto", "Flags", "attackType"]

LABEL_MAP = {
    "normal": 0,
    "attacker": 1,
    "victim": 1,
}

ACTION_LABELS = {
    0: "ALLOW",
    1: "BLOCK",
}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_float(value: str) -> float:
    text = (value or "").strip()
    if not text or text == "---":
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def encode_ip(ip_value: str) -> List[float]:
    parts = (ip_value or "0.0.0.0").strip().split(".")
    padded = [0, 0, 0, 0]
    for idx in range(min(4, len(parts))):
        try:
            padded[idx] = int(parts[idx])
        except ValueError:
            padded[idx] = 0
    return [part / 255.0 for part in padded]


def parse_timestamp(value: str) -> List[float]:
    text = (value or "").strip()
    try:
        dt = datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f")
        return [
            dt.hour / 23.0 if 23 else 0.0,
            dt.minute / 59.0 if 59 else 0.0,
            dt.second / 59.0 if 59 else 0.0,
            dt.weekday() / 6.0 if 6 else 0.0,
        ]
    except ValueError:
        return [0.0, 0.0, 0.0, 0.0]


@dataclass
class PreparedDataset:
    train_x: np.ndarray
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    feature_names: List[str]
    metadata: Dict[str, object]


class FirewallDataset:
    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path

    def sample_rows(self, max_rows: int = 20000, seed: int = 42) -> List[Dict[str, str]]:
        rng = random.Random(seed)
        reservoir: List[Dict[str, str]] = []
        with open(self.csv_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                if idx < max_rows:
                    reservoir.append(row)
                else:
                    replacement = rng.randint(0, idx)
                    if replacement < max_rows:
                        reservoir[replacement] = row
        return reservoir

    def prepare(
        self,
        max_rows: int = 20000,
        train_ratio: float = 0.8,
        seed: int = 42,
    ) -> PreparedDataset:
        rows = self.sample_rows(max_rows=max_rows, seed=seed)
        categorical_maps = {name: {} for name in CATEGORICAL_COLUMNS}
        features: List[List[float]] = []
        labels: List[int] = []

        for row in rows:
            row_features: List[float] = []
            row_features.extend(parse_timestamp(row.get("Date first seen", "")))

            for column in NUMERIC_COLUMNS:
                row_features.append(safe_float(row.get(column, "")))

            row_features.extend(encode_ip(row.get("Src IP Addr", "")))
            row_features.extend(encode_ip(row.get("Dst IP Addr", "")))

            for column in CATEGORICAL_COLUMNS:
                raw = (row.get(column, "") or "").strip()
                mapping = categorical_maps[column]
                if raw not in mapping:
                    mapping[raw] = len(mapping)
                category_id = mapping[raw]
                scale = max(1, len(mapping) - 1)
                row_features.append(category_id / scale if scale else 0.0)

            label_text = (row.get("class", "") or "").strip().lower()
            if label_text not in LABEL_MAP:
                continue
            labels.append(LABEL_MAP[label_text])
            features.append(row_features)

        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int32)

        permutation = np.random.default_rng(seed).permutation(len(x))
        x = x[permutation]
        y = y[permutation]

        split_index = int(len(x) * train_ratio)
        train_x = x[:split_index]
        test_x = x[split_index:]
        train_y = y[:split_index]
        test_y = y[split_index:]

        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0)
        std[std < 1e-6] = 1.0

        train_x = (train_x - mean) / std
        test_x = (test_x - mean) / std

        feature_names = (
            ["hour", "minute", "second", "weekday"]
            + NUMERIC_COLUMNS
            + [f"src_ip_{i}" for i in range(1, 5)]
            + [f"dst_ip_{i}" for i in range(1, 5)]
            + CATEGORICAL_COLUMNS
        )

        metadata = {
            "rows_loaded": int(len(x)),
            "train_rows": int(len(train_x)),
            "test_rows": int(len(test_x)),
            "malicious_ratio": float(y.mean()) if len(y) else 0.0,
            "scaler_mean": mean.tolist(),
            "scaler_std": std.tolist(),
            "categorical_maps": categorical_maps,
        }
        return PreparedDataset(train_x, train_y, test_x, test_y, feature_names, metadata)


class FirewallEnv:
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = features
        self.labels = labels
        self.index = 0
        self.correct = 0

    def reset(self) -> np.ndarray:
        self.index = 0
        self.correct = 0
        return self.features[self.index]

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, int]]:
        label = int(self.labels[self.index])
        reward = self._reward(action, label)
        if (action == 1 and label == 1) or (action == 0 and label == 0):
            self.correct += 1

        self.index += 1
        done = self.index >= len(self.features)
        next_state = np.zeros_like(self.features[0]) if done else self.features[self.index]
        info = {"label": label, "correct": self.correct}
        return next_state, reward, done, info

    @staticmethod
    def _reward(action: int, label: int) -> float:
        if action == 1 and label == 1:
            return 2.5
        if action == 0 and label == 0:
            return 1.2
        if action == 0 and label == 1:
            return -3.0
        return -1.6


class ReplayBuffer:
    def __init__(self, capacity: int = 5000) -> None:
        self.capacity = capacity
        self.buffer: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
        self.position = 0

    def append(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        item = (state.copy(), action, reward, next_state.copy(), done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(item)
        else:
            self.buffer[self.position] = item
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Tuple[np.ndarray, int, float, np.ndarray, bool]]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class MLP:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 0.15, size=(input_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = rng.normal(0, 0.15, size=(hidden_dim, output_dim)).astype(np.float32)
        self.b2 = np.zeros(output_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hidden_linear = x @ self.w1 + self.b1
        hidden = np.tanh(hidden_linear)
        output = hidden @ self.w2 + self.b2
        return hidden, output

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, output = self.forward(x)
        return output

    def soft_update_from(self, other: "MLP", tau: float) -> None:
        self.w1 = (1 - tau) * self.w1 + tau * other.w1
        self.b1 = (1 - tau) * self.b1 + tau * other.b1
        self.w2 = (1 - tau) * self.w2 + tau * other.w2
        self.b2 = (1 - tau) * self.b2 + tau * other.b2


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 48,
        lr: float = 0.001,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.92,
        epsilon_min: float = 0.05,
        tau: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.action_dim = action_dim
        self.gamma = gamma
        self.lr = lr
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.tau = tau
        self.rng = np.random.default_rng(seed)
        self.network = MLP(state_dim, hidden_dim, action_dim, seed=seed)
        self.target_network = MLP(state_dim, hidden_dim, action_dim, seed=seed + 1)
        self.target_network.soft_update_from(self.network, 1.0)
        self.replay = ReplayBuffer()

    def act(self, state: np.ndarray, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_dim))
        q_values = self.network.predict(state[np.newaxis, :])[0]
        return int(np.argmax(q_values))

    def learn(self, batch_size: int = 32) -> float:
        if len(self.replay) < batch_size:
            return 0.0

        batch = self.replay.sample(batch_size)
        states = np.asarray([item[0] for item in batch], dtype=np.float32)
        actions = np.asarray([item[1] for item in batch], dtype=np.int32)
        rewards = np.asarray([item[2] for item in batch], dtype=np.float32)
        next_states = np.asarray([item[3] for item in batch], dtype=np.float32)
        dones = np.asarray([item[4] for item in batch], dtype=np.float32)

        hidden, q_values = self.network.forward(states)
        _, next_q_target = self.target_network.forward(next_states)
        targets = rewards + self.gamma * (1.0 - dones) * np.max(next_q_target, axis=1)

        predicted = q_values[np.arange(batch_size), actions]
        error = predicted - targets
        loss = float(np.mean(error ** 2))

        grad_output = np.zeros_like(q_values)
        grad_output[np.arange(batch_size), actions] = (2.0 / batch_size) * error

        grad_w2 = hidden.T @ grad_output
        grad_b2 = grad_output.sum(axis=0)
        grad_hidden = (grad_output @ self.network.w2.T) * (1 - hidden ** 2)
        grad_w1 = states.T @ grad_hidden
        grad_b1 = grad_hidden.sum(axis=0)

        self.network.w2 -= self.lr * grad_w2
        self.network.b2 -= self.lr * grad_b2
        self.network.w1 -= self.lr * grad_w1
        self.network.b1 -= self.lr * grad_b1
        self.target_network.soft_update_from(self.network, self.tau)
        return loss

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class PolicyGradientAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 48,
        lr: float = 0.0015,
        gamma: float = 0.97,
        seed: int = 123,
    ) -> None:
        self.gamma = gamma
        self.lr = lr
        self.rng = np.random.default_rng(seed)
        self.policy = MLP(state_dim, hidden_dim, action_dim, seed=seed)

    def action_probs(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hidden, logits = self.policy.forward(state[np.newaxis, :])
        shifted = logits[0] - np.max(logits[0])
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.sum(exp_logits)
        return hidden[0], probs

    def act(self, state: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        hidden, probs = self.action_probs(state)
        action = int(self.rng.choice(len(probs), p=probs))
        return action, hidden, probs

    def update(self, trajectories: List[Tuple[np.ndarray, int, float]]) -> float:
        returns = []
        discounted = 0.0
        for _, _, reward in reversed(trajectories):
            discounted = reward + self.gamma * discounted
            returns.append(discounted)
        returns = np.asarray(list(reversed(returns)), dtype=np.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        grad_w1 = np.zeros_like(self.policy.w1)
        grad_b1 = np.zeros_like(self.policy.b1)
        grad_w2 = np.zeros_like(self.policy.w2)
        grad_b2 = np.zeros_like(self.policy.b2)
        loss = 0.0

        for (state, action, _), advantage in zip(trajectories, returns):
            hidden, probs = self.action_probs(state)
            one_hot = np.zeros_like(probs)
            one_hot[action] = 1.0
            grad_logits = -(one_hot - probs) * advantage
            loss += -math.log(max(probs[action], 1e-8)) * float(advantage)

            grad_w2 += np.outer(hidden, grad_logits)
            grad_b2 += grad_logits
            grad_hidden = (self.policy.w2 @ grad_logits) * (1 - hidden ** 2)
            grad_w1 += np.outer(state, grad_hidden)
            grad_b1 += grad_hidden

        scale = 1.0 / max(1, len(trajectories))
        self.policy.w2 -= self.lr * grad_w2 * scale
        self.policy.b2 -= self.lr * grad_b2 * scale
        self.policy.w1 -= self.lr * grad_w1 * scale
        self.policy.b1 -= self.lr * grad_b1 * scale
        return float(loss * scale)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def metric_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    counts = confusion_counts(y_true, y_pred)
    total = max(1, sum(counts.values()))
    accuracy = (counts["tp"] + counts["tn"]) / total
    precision = counts["tp"] / max(1, counts["tp"] + counts["fp"])
    recall = counts["tp"] / max(1, counts["tp"] + counts["fn"])
    f1 = (2 * precision * recall) / max(1e-8, precision + recall)
    detection_rate = recall
    false_positive_rate = counts["fp"] / max(1, counts["fp"] + counts["tn"])
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "detection_rate": float(detection_rate),
        "false_positive_rate": float(false_positive_rate),
        **counts,
    }


class AdaptiveFirewallSystem:
    def __init__(self, dataset_path: str, output_dir: str = "outputs") -> None:
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        ensure_dir(output_dir)
        self.dataset = FirewallDataset(dataset_path)
        self.prepared: PreparedDataset | None = None

    def prepare_data(self, max_rows: int = 20000, seed: int = 42) -> PreparedDataset:
        self.prepared = self.dataset.prepare(max_rows=max_rows, seed=seed)
        return self.prepared

    def train_dqn(
        self,
        episodes: int = 12,
        max_rows: int = 20000,
        seed: int = 42,
    ) -> Dict[str, object]:
        prepared = self.prepared or self.prepare_data(max_rows=max_rows, seed=seed)
        env = FirewallEnv(prepared.train_x, prepared.train_y)
        agent = DQNAgent(state_dim=prepared.train_x.shape[1], seed=seed)
        history = []

        for episode in range(episodes):
            state = env.reset()
            done = False
            total_reward = 0.0
            total_loss = 0.0
            steps = 0

            while not done:
                action = agent.act(state, training=True)
                next_state, reward, done, _ = env.step(action)
                agent.replay.append(state, action, reward, next_state, done)
                loss = agent.learn()
                total_loss += loss
                total_reward += reward
                state = next_state
                steps += 1

            agent.decay_epsilon()
            eval_preds = self._predict_dqn(agent, prepared.test_x)
            metrics = metric_bundle(prepared.test_y, eval_preds)
            history.append(
                {
                    "episode": episode + 1,
                    "reward": total_reward,
                    "avg_loss": total_loss / max(1, steps),
                    "epsilon": agent.epsilon,
                    **metrics,
                }
            )

        final_preds = self._predict_dqn(agent, prepared.test_x)
        final_metrics = metric_bundle(prepared.test_y, final_preds)
        self._save_numpy_model("dqn_model.npz", agent.network, prepared)
        return self._persist_run("dqn", history, final_metrics, prepared)

    def train_policy_gradient(
        self,
        episodes: int = 12,
        max_rows: int = 20000,
        seed: int = 123,
    ) -> Dict[str, object]:
        prepared = self.prepared or self.prepare_data(max_rows=max_rows, seed=seed)
        env = FirewallEnv(prepared.train_x, prepared.train_y)
        agent = PolicyGradientAgent(state_dim=prepared.train_x.shape[1], seed=seed)
        history = []

        for episode in range(episodes):
            state = env.reset()
            done = False
            episode_reward = 0.0
            trajectories: List[Tuple[np.ndarray, int, float]] = []

            while not done:
                action, _, _ = agent.act(state)
                next_state, reward, done, _ = env.step(action)
                trajectories.append((state.copy(), action, reward))
                episode_reward += reward
                state = next_state

            loss = agent.update(trajectories)
            eval_preds = self._predict_pg(agent, prepared.test_x)
            metrics = metric_bundle(prepared.test_y, eval_preds)
            history.append(
                {
                    "episode": episode + 1,
                    "reward": episode_reward,
                    "avg_loss": loss,
                    **metrics,
                }
            )

        final_preds = self._predict_pg(agent, prepared.test_x)
        final_metrics = metric_bundle(prepared.test_y, final_preds)
        self._save_numpy_model("policy_gradient_model.npz", agent.policy, prepared)
        return self._persist_run("policy_gradient", history, final_metrics, prepared)

    def detect_with_saved_model(
        self,
        algorithm: str,
        feature_rows: np.ndarray,
    ) -> np.ndarray:
        filename = "dqn_model.npz" if algorithm == "dqn" else "policy_gradient_model.npz"
        path = os.path.join(self.output_dir, filename)
        bundle = np.load(path, allow_pickle=True)
        model = MLP(
            input_dim=int(bundle["w1"].shape[0]),
            hidden_dim=int(bundle["w1"].shape[1]),
            output_dim=int(bundle["w2"].shape[1]),
        )
        model.w1 = bundle["w1"]
        model.b1 = bundle["b1"]
        model.w2 = bundle["w2"]
        model.b2 = bundle["b2"]
        logits = model.predict(feature_rows)
        if algorithm == "dqn":
            return np.argmax(logits, axis=1)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs = probs / np.sum(probs, axis=1, keepdims=True)
        return np.argmax(probs, axis=1)

    def _predict_dqn(self, agent: DQNAgent, features: np.ndarray) -> np.ndarray:
        q_values = agent.network.predict(features)
        return np.argmax(q_values, axis=1).astype(np.int32)

    def _predict_pg(self, agent: PolicyGradientAgent, features: np.ndarray) -> np.ndarray:
        logits = agent.policy.predict(features)
        return np.argmax(logits, axis=1).astype(np.int32)

    def _save_numpy_model(self, filename: str, model: MLP, prepared: PreparedDataset) -> None:
        np.savez(
            os.path.join(self.output_dir, filename),
            w1=model.w1,
            b1=model.b1,
            w2=model.w2,
            b2=model.b2,
            feature_names=np.asarray(prepared.feature_names, dtype=object),
        )

    def _persist_run(
        self,
        name: str,
        history: List[Dict[str, object]],
        final_metrics: Dict[str, float],
        prepared: PreparedDataset,
    ) -> Dict[str, object]:
        metrics_path = os.path.join(self.output_dir, f"{name}_history.json")
        summary_path = os.path.join(self.output_dir, f"{name}_summary.json")
        csv_path = os.path.join(self.output_dir, f"{name}_history.csv")

        with open(metrics_path, "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "algorithm": name,
                    "final_metrics": final_metrics,
                    "dataset": prepared.metadata,
                },
                handle,
                indent=2,
            )

        if history:
            fieldnames = list(history[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(history)

        return {
            "algorithm": name,
            "history": history,
            "final_metrics": final_metrics,
            "dataset": prepared.metadata,
            "history_path": metrics_path,
            "summary_path": summary_path,
            "csv_path": csv_path,
        }


def format_prediction(action_id: int) -> str:
    return ACTION_LABELS.get(int(action_id), "UNKNOWN")
