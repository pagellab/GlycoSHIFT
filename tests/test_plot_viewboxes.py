from glycoshift.gui.plot_viewboxes import IntensityAxisViewBox


def test_intensity_axis_viewbox_import() -> None:
    vb = IntensityAxisViewBox()
    assert vb._intensity_y_wheel is True
    vb2 = IntensityAxisViewBox(intensity_y_wheel=False)
    assert vb2._intensity_y_wheel is False
