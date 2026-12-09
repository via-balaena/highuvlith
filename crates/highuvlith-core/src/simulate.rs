//! One call from a line/space grating's description to its image and the numbers read off it.
//!
//! [`LineSpace`] names a grating of opaque lines on a bright field, the light and the lens; its
//! [`LineSpace::simulate`] builds the source, optics, mask, a commensurate grid and the
//! imaging engine, and returns the aerial image with its contrast, printed line width and NILS;
//! its [`LineSpace::process_window`] scans dose and focus over the same images. It is the run
//! the documentation's first examples make.
//!
//! # Model status
//!
//! What the engine's imaging is ([`crate::aerial`]): a thin (Kirchhoff) mask, 2 % flare
//! ([`ProjectionOptics::new`]), intensity relative to the clear field. The line width and NILS
//! are read at a constant 0.3 intensity threshold on the row through the field's centre, with
//! no resist model; the process window's resist is a constant threshold
//! ([`ProcessWindow::STATUS`], [`ProcessWindow::NOTES`]).
//!
//! # What it leaves out of the Python package's `simulate_line_space`
//!
//! `with_resist` (the resist profile, and the `dose_mj_cm2` only it read), the `source=`
//! override, and the result's `config`, `status` and `notes`.

use crate::aerial::{AerialImageEngine, ImagingModel, ImagingSettings};
use crate::error::{LithographyError, Result};
use crate::mask::Mask;
use crate::metrics::{self, FeatureTone};
use crate::optics::vector::VectorSettings;
use crate::optics::ProjectionOptics;
use crate::process::{ProcessWindow, ThresholdResist};
use crate::source::{IlluminationShape, VuvSource, MAX_DISK_SIGMA};
use crate::sraf::{dose_to_size_threshold, LineCut};
use crate::types::{Grid2D, GridConfig};

/// Water's index at 193 nm (that of [`ProjectionOptics::immersion_193i`]).
pub const WATER_INDEX_193: f64 = 1.437;

/// The intensity at which [`LineSpaceResult::cd_nm`] and [`LineSpaceResult::nils`] are read.
pub const PRINT_THRESHOLD: f64 = 0.3;

/// A line/space grating and how it is imaged. [`LineSpace::new`] gives the defaults; change a
/// field with struct update syntax: `LineSpace { sigma: 0.3, ..LineSpace::new(65.0, 180.0) }`.
#[derive(Debug, Clone)]
pub struct LineSpace {
    /// Line width at wafer scale (nm), below the pitch.
    pub cd_nm: f64,
    /// Line plus space (nm).
    pub pitch_nm: f64,
    /// The laser line's centre (nm). Default 157.63, the F2 laser.
    pub wavelength_nm: f64,
    /// Numerical aperture. Default 0.75.
    pub na: f64,
    /// Partial coherence of a conventional (disk) fill. Default 0.7.
    pub sigma: f64,
    /// A pupil fill that replaces the disk of `sigma`, refused as the Python package refused it
    /// ([`IlluminationShape::validate`]). Default none.
    pub illumination: Option<IlluminationShape>,
    /// Defocus (nm), in the immersion medium if there is one. Default 0.
    pub focus_nm: f64,
    /// Pixels per side, a power of 2. Default 256.
    pub grid_size: usize,
    /// The pixel asked for (nm): the grid takes the largest pixel not coarser that puts a whole
    /// number of pitches in the field ([`Mask::commensurate_grid`]). Default 1.
    pub pixel_nm: f64,
    /// A fixed number of SOCS kernels. Default none: the engine's accuracy target
    /// ([`ImagingSettings::default`]).
    pub max_kernels: Option<usize>,
    /// The immersion medium's index. Default none: dry, NA below 1. With a medium, NA may
    /// reach 0.95 of its index.
    pub immersion_index: Option<f64>,
    /// Vector (polarized) imaging. Default none: scalar.
    pub vector: Option<VectorSettings>,
}

impl LineSpace {
    /// `cd_nm` lines on a `pitch_nm` pitch, with every other setting at its default.
    pub fn new(cd_nm: f64, pitch_nm: f64) -> Self {
        Self {
            cd_nm,
            pitch_nm,
            wavelength_nm: 157.63,
            na: 0.75,
            sigma: 0.7,
            illumination: None,
            focus_nm: 0.0,
            grid_size: 256,
            pixel_nm: 1.0,
            max_kernels: None,
            immersion_index: None,
            vector: None,
        }
    }

    /// The optics: dry projection optics for NA in [0.01, 0.99], or, with an immersion medium
    /// of index n ≥ 1, immersion optics for NA in [0.01, 0.95·n].
    pub fn optics(&self) -> Result<ProjectionOptics> {
        match self.immersion_index {
            None => {
                if !(0.01..=0.99).contains(&self.na) {
                    return Err(invalid(
                        "na",
                        self.na,
                        "must be in [0.01, 0.99] for dry optics",
                    ));
                }
                ProjectionOptics::new(self.na)
            }
            Some(n) => {
                if n.is_nan() || n < 1.0 {
                    return Err(invalid("immersion_index", n, "must be at least 1"));
                }
                if !(0.01..=0.95 * n).contains(&self.na) {
                    return Err(invalid(
                        "na",
                        self.na,
                        "must be in [0.01, 0.95 x the immersion index]",
                    ));
                }
                ProjectionOptics::immersion(self.na, n)
            }
        }
    }

    /// The imaging engine and mask both [`Self::simulate`] and [`Self::process_window`] use.
    fn engine(&self) -> Result<(AerialImageEngine, Mask)> {
        positive("cd_nm", self.cd_nm)?;
        positive("pitch_nm", self.pitch_nm)?;
        if self.cd_nm >= self.pitch_nm {
            return Err(invalid("cd_nm", self.cd_nm, "must be less than pitch_nm"));
        }
        if !(0.01..MAX_DISK_SIGMA).contains(&self.sigma) {
            return Err(invalid("sigma", self.sigma, "must be in [0.01, 64)"));
        }
        if !self.grid_size.is_power_of_two() {
            return Err(invalid(
                "grid_size",
                self.grid_size as f64,
                "must be a positive power of 2",
            ));
        }
        positive("pixel_nm", self.pixel_nm)?;

        let optics = self.optics()?;
        let mut source = VuvSource::new(self.wavelength_nm, self.sigma, 1.1, 5)?;
        if let Some(fill) = &self.illumination {
            fill.validate()?;
            source.illumination = fill.clone();
        }
        let mask = Mask::line_space(self.cd_nm, self.pitch_nm)?;
        let grid = mask.commensurate_grid(self.grid_size, self.pixel_nm)?;
        let mut settings = ImagingSettings::default();
        if let Some(count) = self.max_kernels {
            settings.max_kernels = count;
            settings.max_truncation_error = None;
        }
        if let Some(vector) = &self.vector {
            settings.imaging_model = ImagingModel::Vector(vector.clone());
        }
        let engine = AerialImageEngine::with_settings(&source, &optics, grid, settings)?;
        Ok((engine, mask))
    }

    /// Image the grating.
    pub fn simulate(&self) -> Result<LineSpaceResult> {
        let (engine, mask) = self.engine()?;
        let image = engine.compute(&mask, self.focus_nm);
        let contrast = engine.image_contrast(&image);
        let x_nm = metrics::pixel_centres(image.data.ncols(), image.x_min_nm, image.x_max_nm);
        let profile = metrics::centre_profile(&image.data);
        let cd_nm =
            metrics::measure_cd_periodic(&profile, &x_nm, PRINT_THRESHOLD, FeatureTone::Dark);
        let nils =
            metrics::nils_periodic(&profile, &x_nm, PRINT_THRESHOLD, FeatureTone::Dark, None);
        Ok(LineSpaceResult {
            image,
            contrast,
            cd_nm,
            nils,
            grid: engine.grid().clone(),
            image_index: self.immersion_index.unwrap_or(1.0),
        })
    }

    /// The grating's focus–exposure process window under a constant-threshold resist
    /// ([`ProcessWindow::compute_threshold_model`]): one image per focus plane, made as
    /// [`Self::simulate`] makes its image, and the line's CD at every dose, in spec within
    /// `scan.cd_tolerance_pct` % of `cd_nm`.
    ///
    /// The images are on this grating's grid, 256 pixels of 1 nm by default, where the Python
    /// package's `process_window` took 128 of 2 nm. The focus planes are the scan's, so a
    /// `focus_nm` other than 0 is refused.
    pub fn process_window(&self, scan: &FocusExposure) -> Result<ProcessWindow> {
        if self.focus_nm != 0.0 {
            return Err(invalid(
                "focus_nm",
                self.focus_nm,
                "must be 0 for a process window: its focus planes are the scan's",
            ));
        }
        let (engine, mask) = self.engine()?;
        let dose_to_clear = match scan.dose_to_clear_mj_cm2 {
            Some(dose) => dose,
            None => {
                let cut = LineCut {
                    x_center_nm: 0.0,
                    y_nm: 0.0,
                    half_width_nm: 0.5 * self.pitch_nm,
                    dark_line: true,
                };
                NOMINAL_DOSE_MJ_CM2 * dose_to_size_threshold(&engine, &mask, &cut, self.cd_nm)?
            }
        };
        let resist = ThresholdResist::new(dose_to_clear)?;
        ProcessWindow::compute_threshold_model(
            &engine,
            &mask,
            &scan.doses_mj_cm2,
            &scan.focuses_nm,
            &resist,
            self.cd_nm,
            scan.cd_tolerance_pct,
        )
    }
}

/// The dose at which, without a given dose to clear, [`LineSpace::process_window`] makes
/// the line print at its CD in focus (mJ/cm²).
pub const NOMINAL_DOSE_MJ_CM2: f64 = 30.0;

/// The doses and focus planes [`LineSpace::process_window`] scans, and its resist.
#[derive(Debug, Clone)]
pub struct FocusExposure {
    /// Doses (mJ/cm²). Default: 21 evenly spaced over [`NOMINAL_DOSE_MJ_CM2`] ± 20 %.
    pub doses_mj_cm2: Vec<f64>,
    /// Focus planes (nm). Default: 17 evenly spaced over ±200 nm.
    pub focuses_nm: Vec<f64>,
    /// The resist's dose to clear `E_th` (mJ/cm²): it clears where `dose · I ≥ E_th`.
    /// Default none: the dose to clear that prints the line at `cd_nm` in focus at
    /// [`NOMINAL_DOSE_MJ_CM2`].
    pub dose_to_clear_mj_cm2: Option<f64>,
    /// The CD tolerance, % of `cd_nm`. Default 10.
    pub cd_tolerance_pct: f64,
}

impl Default for FocusExposure {
    fn default() -> Self {
        Self {
            doses_mj_cm2: linspace(0.8 * NOMINAL_DOSE_MJ_CM2, 1.2 * NOMINAL_DOSE_MJ_CM2, 21),
            focuses_nm: linspace(-200.0, 200.0, 17),
            dose_to_clear_mj_cm2: None,
            cd_tolerance_pct: 10.0,
        }
    }
}

/// `n` evenly spaced values from `start` to `stop`, both included.
fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / (n - 1) as f64;
    let mut values: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
    values[n - 1] = stop;
    values
}

/// What [`LineSpace::simulate`] returns.
#[derive(Debug, Clone)]
pub struct LineSpaceResult {
    /// The aerial image, relative to the clear field.
    pub image: Grid2D<f64>,
    /// `(I_max − I_min) / (I_max + I_min)`, between the pixels where the image's band allows
    /// ([`AerialImageEngine::image_contrast`]).
    pub contrast: f64,
    /// The dark line's width where the centre row crosses [`PRINT_THRESHOLD`]; `None` if no
    /// line prints.
    pub cd_nm: Option<f64>,
    /// The dark line's normalized image log-slope at [`PRINT_THRESHOLD`]; `None` if no line
    /// prints.
    pub nils: Option<f64>,
    /// The commensurate grid the image is on.
    pub grid: GridConfig,
    /// The image-space index: the immersion medium's, else 1.
    pub image_index: f64,
}

fn invalid(name: &'static str, value: f64, reason: &'static str) -> LithographyError {
    LithographyError::InvalidParameter {
        name,
        value,
        reason,
    }
}

fn positive(name: &'static str, value: f64) -> Result<()> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(invalid(name, value, "must be positive and finite"))
    }
}
