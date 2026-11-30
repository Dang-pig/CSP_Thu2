import json
from pathlib import Path
import runpy


functions = runpy.run_path(str(Path(__file__).parents[1] / "scripts/aggregate_metrics.py"))
summarize_metrics = functions["summarize_metrics"]
aggregate_roots = functions["aggregate_roots"]


def test_summary_averages_numeric_fields_and_ignores_epoch_and_non_scalars(tmp_path):
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text(
        '{"epoch": 1, "train_loss": 2.0, "parameter_count": 100, "flags": true}\n'
        '{"epoch": 2, "train_loss": 4.0, "parameter_count": 100, "notes": [1, 2]}\n'
    )

    summary = summarize_metrics(metrics_path)

    assert summary["record_count"] == 2
    assert summary["metrics"]["train_loss"] == {
        "mean": 3.0, "std": 1.4142135623730951, "min": 2.0, "max": 4.0, "count": 2
    }
    assert summary["metrics"]["parameter_count"]["mean"] == 100.0
    assert "epoch" not in summary["metrics"]
    assert "flags" not in summary["metrics"]
    assert "notes" not in summary["metrics"]


def test_aggregation_writes_summary_in_each_run_folder(tmp_path):
    run_dir = tmp_path / "outputs_wlasl" / "run_a"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.jsonl").write_text('{"epoch": 1, "val_accuracy_pct": 80}\n')

    written = aggregate_roots([run_dir.parent])

    assert written == [run_dir / "metrics_summary.json"]
    summary = json.loads(written[0].read_text())
    assert summary["metrics"]["val_accuracy_pct"]["mean"] == 80.0
