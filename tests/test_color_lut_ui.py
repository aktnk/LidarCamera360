import os
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from raven_app.process_runner import ProcessRunner
from raven_app.views.unified_workflow_view import UnifiedWorkflowView


APP = QApplication.instance() or QApplication([])


def test_workflow_passes_the_colour_lut_and_keeps_it_in_the_workspace(tmp_path):
    bag, insv, lut = tmp_path / "scan.bag", tmp_path / "camera.osv", tmp_path / "dlog m.cube"
    for path in (bag, insv, lut):
        path.touch()

    runner = ProcessRunner()
    runner.start_job = Mock(return_value=True)
    view = UnifiedWorkflowView(runner)
    try:
        view.bag_input.setText(str(bag))
        view.insv_input.setText(str(insv))
        view.out_input.setText(str(tmp_path / "output"))

        view._start_workflow()
        assert "--color-lut" not in runner.start_job.call_args.args[0]

        view.color_lut_input.setText(str(lut))
        runner.start_job.reset_mock()
        view._start_workflow()
        args = runner.start_job.call_args.args[0]
        assert args[args.index("--color-lut") + 1] == str(lut)

        state = view.get_workspace_state()
        assert state["color_lut"] == str(lut)
        view.color_lut_input.setText("")
        view.apply_workspace_state(state)
        assert view.color_lut_input.text() == str(lut)
    finally:
        view.close()
