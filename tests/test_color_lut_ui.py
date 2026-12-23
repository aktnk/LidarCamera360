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


class _FakeSignal:
    def connect(self, *_args):
        pass


class _FakeProcess:
    """Stands in for QProcess: records the command instead of starting a child."""
    from PyQt6.QtCore import QProcess as _Real
    ProcessChannelMode, ProcessError = _Real.ProcessChannelMode, _Real.ProcessError
    started = []

    def __init__(self, *_args):
        self.readyReadStandardOutput = self.finished = self.errorOccurred = _FakeSignal()

    def setProcessChannelMode(self, *_args):
        pass

    def start(self, program, arguments):
        _FakeProcess.started.append([program, *arguments])

    def waitForStarted(self, *_args):
        return True


def _cube(path, transform=lambda r, g, b: (r, g, b)):
    rows = ["LUT_3D_SIZE 2"]
    for b in (0.0, 1.0):
        for g in (0.0, 1.0):
            for r in (0.0, 1.0):
                rows.append("%.1f %.1f %.1f" % transform(r, g, b))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _clip(path):
    import av
    import numpy as np
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("h264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 128, 64, "yuv420p"
        image = np.full((64, 128, 3), (30, 90, 200), np.uint8)
        for _ in range(10):
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def test_mask_dialog_previews_frames_through_the_lut(tmp_path, monkeypatch):
    from raven_app import mask_settings_dialog
    from raven_app.mask_settings_dialog import MaskSettingsDialog

    monkeypatch.setattr(mask_settings_dialog, "QProcess", _FakeProcess)
    _FakeProcess.started.clear()
    insv = tmp_path / "clip.insv"
    insv.write_bytes(b"dummy")
    lut = _cube(tmp_path / "dlog m.cube")
    for color_lut, expected in ((lut, str(lut)), (None, None)):
        dialog = MaskSettingsDialog(tmp_path / "dataset", insv_path=insv, color_lut=color_lut)
        try:
            dialog._video_preview_timeline = (0,)
            dialog._pending_frame_extraction_index = 0
            dialog._start_selected_video_frame_extraction()
            command = _FakeProcess.started[-1]
            assert "extract-insv-frame" in command
            if expected is None:
                assert "--color-lut" not in command
            else:
                assert command[command.index("--color-lut") + 1] == expected
        finally:
            dialog._frame_extraction_process = None
            dialog.close()


def test_mask_dialog_reuses_frames_only_when_they_were_made_with_its_lut(tmp_path):
    from raven_app.mask_settings_dialog import MaskSettingsDialog
    from raven_app.video import extract_insv_frames

    video = _clip(tmp_path / "pano.mp4")
    lut = _cube(tmp_path / "inv.cube", lambda r, g, b: (1 - r, 1 - g, 1 - b))
    dataset = tmp_path / "dataset"
    assert extract_insv_frames(video, dataset, fps=2.0, color_lut=lut)

    def lazy(**kwargs):
        dialog = MaskSettingsDialog(dataset, insv_path=video, **kwargs)
        try:
            return dialog._lazy_video_preview
        finally:
            dialog.close()

    assert lazy(color_lut=lut) is False                  # the extracted frames are the LUT's: reuse them
    assert lazy() is True                                # no LUT now: preview fresh frames instead
    broken = tmp_path / "broken.cube"
    broken.write_text("LUT_3D_SIZE 2\n0 0 0\n", encoding="utf-8")
    assert lazy(color_lut=broken) is True                # an unreadable LUT does not break the dialog


def test_workflow_view_hands_its_lut_to_the_mask_dialog(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog

    from raven_app import mask_settings_dialog

    seen = {}

    class _Dialog:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(mask_settings_dialog, "MaskSettingsDialog", _Dialog)
    lut = _cube(tmp_path / "dlog.cube")
    view = UnifiedWorkflowView(ProcessRunner())
    try:
        view.out_input.setText(str(tmp_path / "output"))
        view.color_lut_input.setText(str(lut))
        view._open_mask_settings()
        assert seen["color_lut"] == str(lut)
        view.color_lut_input.setText("")
        view._open_mask_settings()
        assert seen["color_lut"] is None
    finally:
        view.close()
