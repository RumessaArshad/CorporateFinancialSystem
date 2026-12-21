from student_1.pipeline import STEPS, run_student1_pipeline


def test_pipeline_runs_and_produces_outputs():
    run_student1_pipeline()
    for _, _, outputs in STEPS:
        for path in outputs:
            assert path.exists(), f"Missing output: {path}"
