from __future__ import annotations


def run_selected_arm_continuation(*, decision, state, root, data, repo, budgets, d, report, write, publish, run_worker):
    results = state.get("results", {}) if isinstance(state, dict) else {}
    weights = state.get("weights", {"shared": 1, "isolated": 1}) if isinstance(state, dict) else {"shared": 1, "isolated": 1}
    if "shared" in results and "isolated" in results:
        if results["shared"].get("tokens") != results["isolated"].get("tokens"):
            raise ValueError("unequal pilot targets")
    if weights.get("shared") != weights.get("isolated"):
        raise ValueError("unmatched repetition weights")
    selected = decision or {"selected": "shared"}
    if callable(write):
        write(root / "pilot-selection.json", selected)
    if callable(publish):
        publish(root / "pilot-selection.json", "pilot-selection.json")
    if callable(run_worker):
        return run_worker(selected, state, root, data, repo, budgets, d, report)
    return selected
