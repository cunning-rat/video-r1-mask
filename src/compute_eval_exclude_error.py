#!/usr/bin/env python3
"""从 eval_bench 产出的 *_greedy_output.json 统计「非 pipeline error」子集上的准确率。"""
import argparse
import json


def is_pipeline_error(row: dict) -> bool:
    pred = str(row.get("prediction", "")).strip().lower()
    if pred == "error":
        return True
    out = str(row.get("output", "")).replace(" ", "").lower()
    if "<answer>error</answer>" in out:
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Accuracy on samples excluding eval pipeline errors.")
    ap.add_argument("json_path", help="例如 src/r1-v/eval_results/eval_mvbench_xxx_greedy_output.json")
    args = ap.parse_args()

    with open(args.json_path, encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("results")
    if not isinstance(rows, list):
        raise SystemExit("JSON 需含顶层 list 字段 results")

    clean = [r for r in rows if not is_pipeline_error(r)]
    n_err = len(rows) - len(clean)
    if not clean:
        print("没有可用样本（全是 error）。")
        return

    mean_correct = sum(1 for r in clean if r.get("correct")) / len(clean)
    mean_reward = sum(float(r.get("reward", 0.0)) for r in clean) / len(clean)

    print(f"文件: {args.json_path}")
    print(f"总条数: {len(rows)}")
    print(f"判为 pipeline error 的条数: {n_err} ({100.0 * n_err / len(rows):.2f}%)")
    print(f"参与统计条数: {len(clean)}")
    print(f"子集准确率 (mean of correct): {mean_correct:.4f}")
    print(f"子集准确率 (mean of reward):  {mean_reward:.4f}")


if __name__ == "__main__":
    main()
