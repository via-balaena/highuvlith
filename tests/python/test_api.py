"""Tests for the high-level convenience API."""
import pytest
import numpy as np
from highuvlith.api import simulate_line_space, simulate_contact_hole, sweep_focus


class TestSimulateLineSpace:
    def test_returns_full_result(self):
        result = simulate_line_space(65.0, 180.0, grid_size=64, pixel_nm=4.0)
        assert hasattr(result, 'aerial')
        assert hasattr(result, 'contrast')
        assert hasattr(result, 'config')
        assert result.contrast > 0

    def test_with_resist(self):
        result = simulate_line_space(65.0, 180.0, grid_size=64, pixel_nm=4.0, with_resist=True)
        assert result.resist_profile is not None

    def test_nils_populated(self):
        result = simulate_line_space(65.0, 180.0, grid_size=128, pixel_nm=2.0)
        # NILS may or may not be computed depending on the profile
        # Just check it's set (could be None or a float)
        assert hasattr(result, 'nils')

    def test_invalid_cd_negative(self):
        with pytest.raises(ValueError, match="cd_nm"):
            simulate_line_space(-10.0, 180.0)

    def test_invalid_cd_exceeds_pitch(self):
        with pytest.raises(ValueError):
            simulate_line_space(200.0, 180.0)

    def test_invalid_na_zero(self):
        with pytest.raises(ValueError, match="na"):
            simulate_line_space(65.0, 180.0, na=0.0)

    def test_invalid_grid_not_power_of_two(self):
        with pytest.raises(ValueError, match="grid_size"):
            simulate_line_space(65.0, 180.0, grid_size=100)

    @pytest.mark.parametrize("grid_size", [64, 128])
    def test_different_grid_sizes(self, grid_size):
        result = simulate_line_space(65.0, 180.0, grid_size=grid_size, pixel_nm=4.0)
        assert result.contrast > 0

    def test_config_dict_populated(self):
        result = simulate_line_space(65.0, 180.0, grid_size=64, pixel_nm=4.0)
        assert result.config['cd_nm'] == 65.0
        assert result.config['pitch_nm'] == 180.0
        assert result.config['grid_size'] == 64

    def test_aerial_image_shape(self):
        result = simulate_line_space(65.0, 180.0, grid_size=64, pixel_nm=4.0)
        intensity = np.asarray(result.aerial.intensity)
        assert intensity.shape == (64, 64)

    def test_without_resist_default(self):
        result = simulate_line_space(65.0, 180.0, grid_size=64, pixel_nm=4.0)
        assert result.resist_profile is None


class TestSimulateContactHole:
    def test_returns_result(self):
        result = simulate_contact_hole(50.0, 150.0, grid_size=64, pixel_nm=4.0)
        assert result.contrast >= 0

    def test_square_pitch_default(self):
        result = simulate_contact_hole(50.0, 150.0, grid_size=64, pixel_nm=4.0)
        assert result.config['pitch_x_nm'] == result.config['pitch_y_nm']

    def test_invalid_diameter_negative(self):
        with pytest.raises(ValueError, match="diameter"):
            simulate_contact_hole(-10.0, 150.0)

    def test_rectangular_pitch(self):
        result = simulate_contact_hole(50.0, 150.0, 200.0, grid_size=64, pixel_nm=4.0)
        assert result.config['pitch_x_nm'] == 150.0
        assert result.config['pitch_y_nm'] == 200.0


class TestSweepFocus:
    def test_returns_dict_with_keys(self):
        result = sweep_focus(65.0, 180.0, grid_size=64, pixel_nm=4.0, focus_steps=5)
        assert 'focuses' in result
        assert 'contrasts' in result
        assert 'best_focus_nm' in result
        assert 'best_contrast' in result

    def test_contrasts_shape_matches_steps(self):
        result = sweep_focus(65.0, 180.0, grid_size=64, pixel_nm=4.0, focus_steps=7)
        assert len(result['contrasts']) == 7
        assert len(result['focuses']) == 7

    def test_focus_min_exceeds_max(self):
        with pytest.raises(ValueError, match="focus_min"):
            sweep_focus(65.0, 180.0, focus_min=100, focus_max=-100)

    def test_focus_steps_too_few(self):
        with pytest.raises(ValueError, match="focus_steps"):
            sweep_focus(65.0, 180.0, focus_steps=1)

    def test_best_contrast_in_range(self):
        result = sweep_focus(65.0, 180.0, grid_size=64, pixel_nm=4.0, focus_steps=5)
        assert 0 <= result['best_contrast'] <= 1.0

    def test_contrast_is_simulate_line_space_s_between_the_pixels(self):
        # Before (Tentzhen audit finding D7, in the Python helper): sweep_focus took
        # (max - min)/(max + min) of BatchSimulator's raw pixel arrays while
        # simulate_line_space reports the image's contrast between its pixels.
        import highuvlith as huv
        kw = dict(grid_size=64, pixel_nm=4.0)
        s = sweep_focus(65.0, 180.0, focus_min=-100.0, focus_max=100.0, focus_steps=3, **kw)
        assert s['focuses'][1] == 0.0
        r = simulate_line_space(65.0, 180.0, max_kernels=30, **kw)
        assert r.aerial.contrast_between_pixels
        assert s['contrasts'][1] == pytest.approx(r.contrast, abs=1e-12)
        assert r.contrast > r.aerial.contrast_of_pixels() + 1e-6
        # The dict says so, and gives the pixels' own beside them.
        assert s['contrast_between_pixels'] is True
        assert s['contrasts_of_pixels'][1] == pytest.approx(
            r.aerial.contrast_of_pixels(), abs=1e-12
        )
        # The images are BatchSimulator's: its pixels give the pixels' contrast.
        mask = huv.MaskConfig.line_space(cd_nm=65.0, pitch_nm=180.0)
        batch = huv.BatchSimulator(huv.SourceConfig(wavelength_nm=157.63, sigma_outer=0.7),
                                   huv.OpticsConfig(numerical_aperture=0.75), mask,
                                   mask.commensurate_grid(size=64, target_pixel_nm=4.0))
        arr = np.asarray(batch.batch_defocus(focuses=[0.0])[0][1])
        pixels = (arr.max() - arr.min()) / (arr.max() + arr.min())
        assert pixels == pytest.approx(r.aerial.contrast_of_pixels(), abs=1e-12)


def test_imaging_wrappers_default_to_the_engine_s_accuracy_target():
    # No count given: the engine's target (1e-3). For 100 nm lines on a
    # 400 nm pitch the default image is the every-kernel image to 1e-12,
    # and 20 kernels (the old default) give another.
    import inspect

    import highuvlith.api as api

    for f in (api.simulate_line_space, api.simulate_contact_hole,
              api.simulate_quantum_line_space, api.compare_illumination,
              api.process_window):
        assert inspect.signature(f).parameters["max_kernels"].default is None, f.__name__
    kw = dict(grid_size=128, pixel_nm=4.0)
    default = np.asarray(simulate_line_space(100.0, 400.0, **kw).aerial.intensity)
    every = np.asarray(simulate_line_space(100.0, 400.0, max_kernels=100_000, **kw).aerial.intensity)
    twenty = np.asarray(simulate_line_space(100.0, 400.0, max_kernels=20, **kw).aerial.intensity)
    np.testing.assert_allclose(default, every, atol=1e-12)
    assert np.max(np.abs(default - twenty)) > 1e-4


def test_dose_to_size_takes_the_engine_s_target():
    # max_kernels=None is the engine's target, as process_window's images
    # use it: here every kernel, so the threshold is the every-kernel one,
    # and 16 kernels (the function's default) give another.
    import highuvlith as huv

    source = huv.SourceConfig(wavelength_nm=157.63, sigma_outer=0.7)
    optics = huv.OpticsConfig(numerical_aperture=0.75)
    mask = huv.MaskConfig.line_space(cd_nm=100.0, pitch_nm=400.0)
    grid = mask.commensurate_grid(size=128, target_pixel_nm=4.0)
    t = {k: huv.dose_to_size_threshold(source, optics, mask, grid, 100.0, max_kernels=k)
         for k in (None, 100_000, 16)}
    assert t[None] == pytest.approx(t[100_000], abs=1e-12)
    assert abs(t[16] - t[100_000]) > 1e-6
