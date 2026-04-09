import json
import os
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from rl_firewall import ACTION_LABELS, AdaptiveFirewallSystem, format_prediction


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


class FirewallApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Adaptive RL Firewall")
        self.root.geometry("1200x780")
        self.root.configure(bg="#f3efe6")

        self.system = AdaptiveFirewallSystem(DATASET_PATH, OUTPUT_DIR)
        self.current_results = {}
        self.current_algorithm = tk.StringVar(value="dqn")
        self.row_limit = tk.StringVar(value="12000")
        self.episodes = tk.StringVar(value="8")
        self.status = tk.StringVar(value="Ready")

        self._build_ui()

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f3efe6")
        style.configure("Card.TFrame", background="#fffaf2")
        style.configure("TLabel", background="#f3efe6", foreground="#2d2a26", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Georgia", 18, "bold"), background="#f3efe6")
        style.configure("TButton", font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", font=("Consolas", 10), rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))

        wrapper = ttk.Frame(self.root, padding=18)
        wrapper.pack(fill="both", expand=True)

        top = ttk.Frame(wrapper)
        top.pack(fill="x")
        ttk.Label(top, text="Adaptive Firewall with Deep RL", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            top,
            text="Train Deep Q-Learning and Policy Gradient agents on network-flow traffic and inspect detection behavior.",
        ).pack(anchor="w", pady=(6, 12))

        control_card = ttk.Frame(wrapper, style="Card.TFrame", padding=14)
        control_card.pack(fill="x", pady=(0, 12))

        ttk.Label(control_card, text="Algorithm").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            control_card,
            textvariable=self.current_algorithm,
            values=["dqn", "policy_gradient"],
            state="readonly",
            width=22,
        ).grid(row=0, column=1, padx=8, pady=4, sticky="w")

        ttk.Label(control_card, text="Sample Rows").grid(row=0, column=2, sticky="w")
        ttk.Entry(control_card, textvariable=self.row_limit, width=12).grid(row=0, column=3, padx=8, pady=4)

        ttk.Label(control_card, text="Episodes").grid(row=0, column=4, sticky="w")
        ttk.Entry(control_card, textvariable=self.episodes, width=12).grid(row=0, column=5, padx=8, pady=4)

        ttk.Button(control_card, text="Train Model", command=self.start_training).grid(row=0, column=6, padx=12)
        ttk.Button(control_card, text="Load Last Summary", command=self.load_last_summary).grid(row=0, column=7)
        ttk.Label(control_card, textvariable=self.status).grid(row=1, column=0, columnspan=8, sticky="w", pady=(8, 0))

        content = ttk.Frame(wrapper)
        content.pack(fill="both", expand=True)

        left = ttk.Frame(content)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right = ttk.Frame(content)
        right.pack(side="left", fill="both", expand=True)

        metrics_card = ttk.Frame(left, style="Card.TFrame", padding=14)
        metrics_card.pack(fill="x", pady=(0, 12))
        ttk.Label(metrics_card, text="Evaluation Summary", font=("Georgia", 14, "bold"), background="#fffaf2").pack(anchor="w")
        self.metrics_text = tk.Text(metrics_card, height=10, width=60, bg="#fffaf2", relief="flat", font=("Consolas", 10))
        self.metrics_text.pack(fill="x", pady=(10, 0))

        viz_card = ttk.Frame(left, style="Card.TFrame", padding=14)
        viz_card.pack(fill="x", expand=False)
        ttk.Label(viz_card, text="Training Curves", font=("Georgia", 14, "bold"), background="#fffaf2").pack(anchor="w")
        chart_frame = ttk.Frame(viz_card, style="Card.TFrame")
        chart_frame.pack(fill="x", pady=(10, 0))
        self.chart = tk.Canvas(chart_frame, bg="#fffdf8", width=520, height=180, highlightthickness=0)
        self.chart.grid(row=0, column=0, sticky="nsew")
        self.chart.bind("<Configure>", self._on_chart_resize)
        self.chart_scroll_x = ttk.Scrollbar(chart_frame, orient="horizontal", command=self.chart.xview)
        self.chart_scroll_x.grid(row=1, column=0, sticky="ew")
        self.chart_scroll_y = ttk.Scrollbar(chart_frame, orient="vertical", command=self.chart.yview)
        self.chart_scroll_y.grid(row=0, column=1, sticky="ns")
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(0, weight=1)
        self.chart.configure(xscrollcommand=self.chart_scroll_x.set, yscrollcommand=self.chart_scroll_y.set)

        confusion_card = ttk.Frame(right, style="Card.TFrame", padding=14)
        confusion_card.pack(fill="x", pady=(0, 12))
        ttk.Label(confusion_card, text="Confusion Matrix", font=("Georgia", 14, "bold"), background="#fffaf2").pack(anchor="w")
        self.confusion = tk.Canvas(confusion_card, bg="#fffdf8", height=220, highlightthickness=0)
        self.confusion.pack(fill="x", pady=(10, 0))

        table_card = ttk.Frame(right, style="Card.TFrame", padding=14)
        table_card.pack(fill="both", expand=True)
        ttk.Label(table_card, text="Action Mapping", font=("Georgia", 14, "bold"), background="#fffaf2").pack(anchor="w")

        self.prediction_table = ttk.Treeview(table_card, columns=("action", "meaning"), show="headings", height=6)
        self.prediction_table.heading("action", text="Action ID")
        self.prediction_table.heading("meaning", text="Firewall Decision")
        self.prediction_table.column("action", width=110, anchor="center")
        self.prediction_table.column("meaning", width=220, anchor="w")
        self.prediction_table.pack(fill="x", pady=(10, 0))
        for action, label in ACTION_LABELS.items():
            self.prediction_table.insert("", "end", values=(action, label))

        detector_card = ttk.Frame(table_card, style="Card.TFrame")
        detector_card.pack(fill="x", pady=(18, 0))
        ttk.Label(detector_card, text="Quick Test on Last Evaluation Set").pack(anchor="w")
        ttk.Button(detector_card, text="Run Detection Preview", command=self.run_detection_preview).pack(anchor="w", pady=(8, 6))
        self.preview_text = tk.Text(detector_card, height=12, bg="#fffaf2", relief="flat", font=("Consolas", 10))
        self.preview_text.pack(fill="both", expand=True)

    def start_training(self) -> None:
        try:
            rows = int(self.row_limit.get())
            episodes = int(self.episodes.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Sample rows and episodes must be integers.")
            return

        self.status.set("Training in progress...")
        worker = threading.Thread(target=self._train_worker, args=(rows, episodes), daemon=True)
        worker.start()

    def _train_worker(self, rows: int, episodes: int) -> None:
        algorithm = self.current_algorithm.get()
        try:
            if algorithm == "dqn":
                results = self.system.train_dqn(max_rows=rows, episodes=episodes)
            else:
                results = self.system.train_policy_gradient(max_rows=rows, episodes=episodes)
            self.current_results = results
            self.root.after(0, self.render_results)
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Training Error", str(exc)))
            self.root.after(0, lambda: self.status.set("Training failed"))

    def render_results(self) -> None:
        results = self.current_results
        metrics = results.get("final_metrics", {})
        dataset = results.get("dataset", {})
        lines = [
            f"Algorithm       : {results.get('algorithm', '').upper()}",
            f"Rows loaded     : {dataset.get('rows_loaded', 0)}",
            f"Train / Test    : {dataset.get('train_rows', 0)} / {dataset.get('test_rows', 0)}",
            f"Malicious ratio : {dataset.get('malicious_ratio', 0):.4f}",
            "",
            f"Accuracy        : {metrics.get('accuracy', 0):.4f}",
            f"Precision       : {metrics.get('precision', 0):.4f}",
            f"Recall          : {metrics.get('recall', 0):.4f}",
            f"F1 Score        : {metrics.get('f1_score', 0):.4f}",
            f"Detection Rate  : {metrics.get('detection_rate', 0):.4f}",
            f"False Pos Rate  : {metrics.get('false_positive_rate', 0):.4f}",
        ]
        self.metrics_text.delete("1.0", "end")
        self.metrics_text.insert("1.0", "\n".join(lines))
        self._draw_chart(results.get("history", []))
        self._draw_confusion(metrics)
        self.status.set(f"Training complete. Summary saved to {results.get('summary_path')}")

    def _draw_chart(self, history) -> None:
        self.chart.delete("all")
        if not history:
            self.chart.configure(scrollregion=(0, 0, 0, 0))
            return

        visible_width = max(420, self.chart.winfo_width() or 420)
        visible_height = max(180, self.chart.winfo_height() or 180)
        width = max(760, 120 + len(history) * 90)
        height = 260
        left_padding = 46
        right_padding = 28
        top_padding = 36
        bottom_padding = 46
        reward_values = [row["reward"] for row in history]

        min_reward = min(reward_values)
        max_reward = max(reward_values)
        if abs(max_reward - min_reward) < 1e-6:
            max_reward += 1.0

        self.chart.configure(scrollregion=(0, 0, width, height))
        self.chart.create_text(20, 12, text="Reward", fill="#b4512d", anchor="w", font=("Segoe UI", 10, "bold"))
        self.chart.create_text(90, 12, text="F1 Score", fill="#1f6f78", anchor="w", font=("Segoe UI", 10, "bold"))
        self.chart.create_line(left_padding, height - bottom_padding, width - right_padding, height - bottom_padding, fill="#777")
        self.chart.create_line(left_padding, top_padding, left_padding, height - bottom_padding, fill="#777")

        reward_points = []
        f1_points = []
        episodes = len(history)
        for idx, row in enumerate(history):
            x = left_padding + (idx / max(1, episodes - 1)) * (width - left_padding - right_padding)
            reward_norm = (row["reward"] - min_reward) / (max_reward - min_reward)
            reward_y = height - bottom_padding - reward_norm * (height - top_padding - bottom_padding)
            f1_y = height - bottom_padding - row["f1_score"] * (height - top_padding - bottom_padding)
            reward_points.extend([x, reward_y])
            f1_points.extend([x, f1_y])
            self.chart.create_text(x, height - 12, text=str(row["episode"]), font=("Segoe UI", 8))

        self.chart.create_line(*reward_points, fill="#b4512d", width=3, smooth=True)
        self.chart.create_line(*f1_points, fill="#1f6f78", width=3, smooth=True)
        self.chart.create_text(width / 2, height - 28, text="Episodes", font=("Segoe UI", 9, "bold"), fill="#555")
        self.chart.create_text(18, height / 2, text="Value", angle=90, font=("Segoe UI", 9, "bold"), fill="#555")
        self.chart.xview_moveto(0)
        self.chart.yview_moveto(0)

    def _on_chart_resize(self, _event) -> None:
        if self.current_results.get("history"):
            self._draw_chart(self.current_results["history"])

    def _draw_confusion(self, metrics) -> None:
        self.confusion.delete("all")
        boxes = [
            ("TN", metrics.get("tn", 0), 30, 30, "#d9ead3"),
            ("FP", metrics.get("fp", 0), 190, 30, "#f4cccc"),
            ("FN", metrics.get("fn", 0), 30, 120, "#fce5cd"),
            ("TP", metrics.get("tp", 0), 190, 120, "#cfe2f3"),
        ]
        self.confusion.create_text(160, 12, text="Predicted Firewall Actions", font=("Segoe UI", 10, "bold"))
        for label, value, x, y, color in boxes:
            self.confusion.create_rectangle(x, y, x + 120, y + 70, fill=color, outline="#666")
            self.confusion.create_text(x + 60, y + 22, text=label, font=("Segoe UI", 10, "bold"))
            self.confusion.create_text(x + 60, y + 46, text=str(value), font=("Consolas", 12))
        self.confusion.create_text(160, 206, text="Top row: normal traffic    Bottom row: malicious traffic", font=("Segoe UI", 9))

    def run_detection_preview(self) -> None:
        if not self.current_results:
            messagebox.showinfo("No Results", "Train a model or load a summary first.")
            return

        prepared = self.system.prepared
        if prepared is None:
            rows_loaded = int(self.current_results.get("dataset", {}).get("rows_loaded", 2000))
            prepared = self.system.prepare_data(max_rows=rows_loaded)

        algorithm = self.current_results["algorithm"]
        sample = prepared.test_x[:8]
        predictions = self.system.detect_with_saved_model(algorithm, sample)
        lines = []
        for idx, pred in enumerate(predictions):
            actual = "BLOCK" if int(prepared.test_y[idx]) == 1 else "ALLOW"
            lines.append(f"Row {idx:02d}: predicted={format_prediction(int(pred))}  actual={actual}")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", "\n".join(lines))

    def load_last_summary(self) -> None:
        algorithm = self.current_algorithm.get()
        path = os.path.join(OUTPUT_DIR, f"{algorithm}_summary.json")
        history_path = os.path.join(OUTPUT_DIR, f"{algorithm}_history.json")
        if not os.path.exists(path):
            messagebox.showinfo("Missing Summary", f"No saved summary found for {algorithm}.")
            return

        with open(path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        history = []
        if os.path.exists(history_path):
            with open(history_path, "r", encoding="utf-8") as handle:
                history = json.load(handle)
        self.current_results = {
            "algorithm": summary["algorithm"],
            "final_metrics": summary["final_metrics"],
            "dataset": summary["dataset"],
            "history": history,
            "summary_path": path,
        }
        self.render_results()


def main() -> None:
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError("data.csv was not found in the project directory.")
    root = tk.Tk()
    FirewallApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
