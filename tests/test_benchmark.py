import sys

from rsmuca.utils import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import benchmark_efficiency as be  # noqa: E402


def _row(stage, prec, params, lat, status="ok"):
    return {"stage": stage, "model": be.STAGES[stage][2], "precision": prec, "params_M": params,
            "latency_ms_per_image": lat, "latency_ms_std": "1.00", "status": status}


def test_stages_cover_b0_and_b2_students():
    assert be.STAGES["student_b2"][:2] == ("configs/student_b2.yaml", "b2")
    assert be.STAGES["student_b2"][3] == "student"      # checkpoints are saved with stage "student"


def test_comparison_has_one_row_per_student_and_precision():
    rows = [_row("teacher", "FP32", "84.599", "", "OOM"), _row("teacher", "FP16 (autocast)", "84.599", "400.00"),
            _row("student", "FP32", "3.716", "100.00"), _row("student", "FP16 (autocast)", "3.716", "80.00"),
            _row("student_b2", "FP32", "27.353", "200.00"), _row("student_b2", "FP16 (autocast)", "27.353", "160.00")]
    comp = be.comparison_rows(rows)
    assert [(c["student_model"], c["precision"]) for c in comp] == [
        (be.STAGES["student"][2], "FP32"), (be.STAGES["student"][2], "FP16 (autocast)"),
        (be.STAGES["student_b2"][2], "FP32"), (be.STAGES["student_b2"][2], "FP16 (autocast)")]
    assert comp[0]["teacher_latency_ms"] == "OOM" and comp[0]["speedup_x"] == ""
    assert comp[3]["speedup_x"] == "2.50" and comp[3]["param_reduction_x"] == "3.1"


def test_final_student_is_compared_with_final_teacher_only():
    rows = [_row("teacher", "FP16 (autocast)", "84.599", "400.00"),
            _row("final_teacher", "FP16 (autocast)", "336.643", "900.00"),
            _row("final_student", "FP16 (autocast)", "47.229", "300.00"),
            _row("student_b2", "FP16 (autocast)", "27.353", "160.00")]
    comp = {c["student_model"]: c for c in be.comparison_rows(rows)}
    fin = comp[be.STAGES["final_student"][2]]
    assert fin["teacher_model"] == be.STAGES["final_teacher"][2]
    assert fin["speedup_x"] == "3.00" and fin["param_reduction_x"] == "7.1"
    assert comp[be.STAGES["student_b2"][2]]["teacher_model"] == be.STAGES["teacher"][2]
    assert be.STAGES["final_teacher"][3] == "teacher" and be.STAGES["final_student"][3] == "student"
