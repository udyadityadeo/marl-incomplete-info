import json

import numpy as np
import pytest

from src.eval import plot_frontier_and_profiles as plots


def test_frontier_uses_ten_seed_summary_and_rejects_incomplete_data(tmp_path):
    data = {"summaries": {}, "metrics": {}}
    for env, encoder, radius in (("simple_spread", "mlp", 0.35),
                                 ("kaz", "gru", 0.35),
                                 ("cpong", "gru", 0.45)):
        for i, comm in enumerate(plots.COLORS):
            key = f"{env}/{encoder}/r{radius}/{comm}"
            data["summaries"][key] = {"n_seeds": 10, "iqm": i + 0.25}
            data["metrics"][key] = {
                "returns": [i] * 10,
                "probe_mse": [i + 1.0] * 10,
                "loads": [0.0] * 10,
                "entropies": [0.0] * 10,
            }
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(data))

    result = plots.load_frontier_data(path)
    assert result["cooperative_pong"]["iqm"]["attention"] == 2.25
    assert result["kaz"]["mse"]["belief_attention"] == 4.0
    assert "n=10" in result["simple_spread"]["label"]

    data["metrics"]["kaz/gru/r0.35/no_comm"]["returns"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="ten seed-level values"):
        plots.load_frontier_data(path)


def test_profiles_use_exact_seed_range(tmp_path):
    for comm in plots.COLORS:
        for seed in (*plots.SEEDS, 52):
            path = tmp_path / f"{comm}_mlp_N3_r0.35_seed{seed}.csv"
            rows = ["update,mean_return,attn_entropy"]
            rows.extend(f"{update},{seed},0.5" for update in range(1, 1001))
            path.write_text("\n".join(rows) + "\n")

    scores, curves = plots.load_r035_runs(tmp_path)
    for comm in plots.COLORS:
        np.testing.assert_array_equal(scores[comm], np.arange(42, 52))
        assert curves[comm].shape == (10, 1000)