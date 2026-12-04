"""Write synthetic SOBHB submissions in the level-2 layout, for development only.

The stand-ins let the workshop notebook run before the real submissions exist. The
fictitious example catalogue, written by ``dev/make_sobhb_example_catalogue.py``, sets
the centres of the posteriors, and three fictitious pipelines (``pipeline_a``,
``pipeline_b`` and ``pipeline_c``) write one posterior per injection with stand-in
widths: a plausible order for SOBHBs at an SNR of 8 to 19, not a physics result. The
reference frequency f_ref is the frequency of the (2, 2) harmonic at the reference
time. The files follow the layout of the run 1a MBHB submissions: one index file per
submission with the table ``sources/detection`` and one posterior file with one
structured dataset per source.

Every posterior is drawn from a Gaussian in the sampled parameters and cut by the run 2
prior (rejection, so that a posterior near an edge is truncated as a real sampler
would). The draws are independent and in random order, so the stand-ins are already
thinned. A random offset of order one posterior width moves each source away from its
injection and is the same in all submissions (the noise realisation that they share); a
small extra offset makes the submissions differ.

Problems planted in the stand-ins, each in one place only:

1. Shifted pair: the ``pipeline_c`` source of injection 1 has its distance and
   inclination centred 2.5 posterior widths away from the other two submissions.
2. Railing: the ``pipeline_b`` source of injection 0 has the primary spin centred at
   0.9 with width 0.3, so the prior bound at 1 cuts it.
3. Bimodal sky: the ``pipeline_a`` source of injection 3 has 30 per cent of its draws
   at the antipode of the ecliptic position.
4. Wider posterior: the ``pipeline_b`` source of injection 2 has every width doubled.
5. Missed source: ``pipeline_c`` has no source for injection 5.
6. False source: ``pipeline_b`` has an extra source at f_ref = 0.0042 Hz that matches
   no injection.
7. Polarisation split: the ``pipeline_c`` source of injection 4 puts 40 per cent of its
   draws at psi + pi, the waveform symmetry that the notebook folds away.
8. Label errors: ``pipeline_b`` writes ``source_<ID>`` labels, and the labels of the
   sources of injections 4 and 5 are swapped.
9. Mass-prior railing comes for free: the chirp mass of injection 4 allows only
   q in [0.741, 0.867] under the prior, and injections 0 and 2 lie near q = 1.

The submissions also differ in their files, as the real pipelines do: ``pipeline_a`` and
``pipeline_b`` write variable-length strings (``pipeline_b`` with the aliases
``polarization`` and ``chi1``), and ``pipeline_c`` writes fixed-length bytes.

Run it in the workshop environment, after the example catalogue exists. The default
output folder is ``data/sobhb_example``:

    uv run python dev/make_sobhb_standins.py

The layout writers are separate functions, so that a generator of another source type
can copy them.
"""

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

SEED = 2026
WORKSHOP_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_CATALOGUE = (
    WORKSHOP_DIRECTORY / "data" / "catalogues" / "sobhb_example_catalogue.hdf5"
)
DEFAULT_OUTPUT = WORKSHOP_DIRECTORY / "data" / "sobhb_example"

TWO_PI = 2.0 * math.pi
# * Mean obliquity of the ecliptic at J2000 (IAU 2006), 84381.406 arcsec, in radians.
OBLIQUITY = math.radians(84381.406 / 3600.0)

# * Stand-in widths: relative for chirp mass, f_ref and distance, else absolute.
CHIRP_MASS_RELATIVE_WIDTH = 1e-4
FREQUENCY_RELATIVE_WIDTH = 1e-7
DISTANCE_RELATIVE_WIDTH = 0.30
MASS_RATIO_WIDTH = 0.1
SPIN_WIDTH = 0.3
INCLINATION_WIDTH = 0.3
POLARISATION_WIDTH = 0.3
PHASE_WIDTH = 0.5
SKY_WIDTH = 0.02
CHIRP_MASS_RATIO_CORRELATION = -0.6
SPIN_CORRELATION = 0.5

# * Offsets in posterior widths: one shared by all submissions, one per submission.
SHARED_OFFSET_SCALE = 1.0
SUBMISSION_OFFSET_SCALE = 0.01

FALSE_SOURCE_FREQUENCY = 0.0042
# * The parameters that the Gaussian draws, in the order of the standard normals.
SAMPLED_NAMES = (
    "chirp_mass",
    "mass_ratio",
    "spin_1",
    "spin_2",
    "f_ref",
    "inclination",
    "polarisation",
    "phase",
    "distance",
    "right_ascension",
    "declination",
)
POSTERIOR_FIELDS = (
    "primary_mass_det_frame",
    "secondary_mass_det_frame",
    "spin_1",
    "spin_2",
    "f_ref",
    "inclination",
    "polarisation",
    "phase_tref",
    "luminosity_distance",
    "right_ascension",
    "declination",
    "loglikelihood",
    "logprior",
)
FIELD_ALIASES = {"polarisation": "polarization", "spin_1": "chi1"}


@dataclass(frozen=True)
class SubmissionSpec:
    """How one fictitious pipeline writes its files."""

    name: str
    draws: int
    loglikelihood_offset: float
    string_kind: str  # "variable" (Erebor) or "fixed" (GeeMoo)
    label_style: str  # "plain", "source_prefix" or "float_text"
    aliases: bool
    missed_injection: int | None = None
    swapped_labels: tuple[int, int] | None = None


@dataclass
class SourceSpec:
    """The centre, the widths and the planted features of one posterior."""

    injection_id: int | None
    centre: dict[str, float]
    widths: dict[str, float]
    label: str
    second_sky_fraction: float = 0.0
    polarisation_split_fraction: float = 0.0
    problems: list[str] = field(default_factory=list)


class DetectionRow(NamedTuple):
    """One row of the table ``sources/detection``."""

    source_id: str
    known_injection: str
    detection_statistic: float


SUBMISSIONS = (
    SubmissionSpec("pipeline_a", 5_000, 1e3, "variable", "plain", False),
    SubmissionSpec(
        "pipeline_b",
        2_000,
        -4e2,
        "variable",
        "source_prefix",
        True,
        swapped_labels=(4, 5),
    ),
    SubmissionSpec(
        "pipeline_c",
        4_000,
        2.5e4,
        "fixed",
        "float_text",
        False,
        missed_injection=5,
    ),
)


# * Reading the catalogue and setting the centres of the posteriors


def read_injections(catalogue_path: Path) -> dict[str, np.ndarray]:
    """Return the datasets of the group ``Binaries`` of the injection catalogue."""
    with h5py.File(catalogue_path, "r") as file:
        return {key: dataset[()] for key, dataset in file["Binaries"].items()}


def injection_centres(injections: dict[str, np.ndarray]) -> list[dict[str, float]]:
    """Return the posterior centres in the sampled parameters, one per injection."""
    count = len(injections["ID"])
    # * The catalogue holds no GW phase, so the phase is random.
    phases = np.random.default_rng(np.random.SeedSequence([SEED, 1])).uniform(
        0.0, TWO_PI, size=count
    )
    primary = injections["PrimaryMassSSBFrame"]
    secondary = injections["SecondaryMassSSBFrame"]
    chirp_mass = (primary * secondary) ** 0.6 / (primary + secondary) ** 0.2
    return [
        {
            "chirp_mass": float(chirp_mass[row]),
            "mass_ratio": float(secondary[row] / primary[row]),
            "spin_1": float(injections["PrimarySpinCompZ"][row]),
            "spin_2": float(injections["SecondarySpinCompZ"][row]),
            # * The submissions report f_ref as the (2, 2) frequency at the
            # * reference time.
            "f_ref": float(injections["GW22FrequencySSBFrame"][row]),
            "inclination": float(injections["InclinationAngle"][row]),
            "polarisation": float(injections["PolarisationAngle"][row]),
            "phase": float(phases[row]),
            # * The catalogue gives the distance in Mpc, the posteriors in Gpc.
            "distance": float(injections["LuminosityDistance"][row]) / 1000.0,
            "right_ascension": float(injections["RightAscension"][row]),
            "declination": float(injections["Declination"][row]),
        }
        for row in range(count)
    ]


def base_widths(centre: dict[str, float]) -> dict[str, float]:
    """Return the stand-in posterior widths of a source in its parameter units."""
    return {
        "chirp_mass": CHIRP_MASS_RELATIVE_WIDTH * centre["chirp_mass"],
        "mass_ratio": MASS_RATIO_WIDTH,
        "spin_1": SPIN_WIDTH,
        "spin_2": SPIN_WIDTH,
        "f_ref": FREQUENCY_RELATIVE_WIDTH * centre["f_ref"],
        "inclination": INCLINATION_WIDTH,
        "polarisation": POLARISATION_WIDTH,
        "phase": PHASE_WIDTH,
        "distance": DISTANCE_RELATIVE_WIDTH * centre["distance"],
        "right_ascension": SKY_WIDTH,
        "declination": SKY_WIDTH,
    }


def shifted_centre(
    centre: dict[str, float], widths: dict[str, float], offsets_in_widths: np.ndarray
) -> dict[str, float]:
    """Return the centre moved by offsets that are given in posterior widths."""
    moved = dict(centre)
    for name, offset in zip(SAMPLED_NAMES, offsets_in_widths, strict=True):
        moved[name] = centre[name] + offset * widths[name]
    return moved


# * The antipode of the ecliptic position, for the second sky mode


def unit_vector(azimuth: float, latitude: float) -> np.ndarray:
    """Return the unit vector of a position given by azimuth and latitude."""
    return np.array(
        [
            math.cos(latitude) * math.cos(azimuth),
            math.cos(latitude) * math.sin(azimuth),
            math.sin(latitude),
        ]
    )


def rotate_about_x(vector: np.ndarray, angle: float) -> np.ndarray:
    """Return a vector rotated about the x axis by an angle in radians."""
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    return rotation @ vector


def vector_to_angles(vector: np.ndarray) -> tuple[float, float]:
    """Return the azimuth in [0, 2 pi) and the latitude of a unit vector."""
    azimuth = math.atan2(vector[1], vector[0]) % TWO_PI
    return azimuth, math.asin(max(-1.0, min(1.0, float(vector[2]))))


def equatorial_to_ecliptic(
    right_ascension: float, declination: float
) -> tuple[float, float]:
    """Return the ecliptic longitude and latitude of an equatorial position."""
    try:
        from astropy import units
        from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
    except ImportError:
        # ? Without astropy, rotate about the x axis by the obliquity.
        rotated = rotate_about_x(unit_vector(right_ascension, declination), -OBLIQUITY)
        return vector_to_angles(rotated)
    position = SkyCoord(
        right_ascension * units.rad, declination * units.rad, frame="icrs"
    ).transform_to(BarycentricMeanEcliptic())
    return float(position.lon.rad), float(position.lat.rad)


def ecliptic_to_equatorial(longitude: float, latitude: float) -> tuple[float, float]:
    """Return the right ascension and declination of an ecliptic position."""
    try:
        from astropy import units
        from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
    except ImportError:
        rotated = rotate_about_x(unit_vector(longitude, latitude), OBLIQUITY)
        return vector_to_angles(rotated)
    position = SkyCoord(
        longitude * units.rad, latitude * units.rad, frame=BarycentricMeanEcliptic()
    ).transform_to("icrs")
    return float(position.ra.rad), float(position.dec.rad)


def ecliptic_antipode(
    right_ascension: float, declination: float
) -> tuple[float, float]:
    """Return the equatorial position at the antipode of the ecliptic position.

    The antipode has the ecliptic longitude plus pi and the negated latitude.
    """
    longitude, latitude = equatorial_to_ecliptic(right_ascension, declination)
    return ecliptic_to_equatorial((longitude + math.pi) % TWO_PI, -latitude)


# * Drawing the posteriors


def primary_mass(chirp_mass: np.ndarray, mass_ratio: np.ndarray) -> np.ndarray:
    """Return m1 = chirp (1 + q)^(1/5) / q^(3/5), the inverse of (chirp, q)."""
    return chirp_mass * (1.0 + mass_ratio) ** 0.2 / mass_ratio**0.6


def draw_batch(
    rng: np.random.Generator,
    centre: dict[str, float],
    widths: dict[str, float],
    count: int,
) -> dict[str, np.ndarray]:
    """Draw candidates from the Gaussian of a source, before the prior cut."""
    standard = dict(
        zip(
            SAMPLED_NAMES, rng.standard_normal((len(SAMPLED_NAMES), count)), strict=True
        )
    )
    deviations = dict(standard)
    # * Correlate q with the chirp mass, and the second spin with the first.
    correlation = CHIRP_MASS_RATIO_CORRELATION
    deviations["mass_ratio"] = (
        correlation * standard["chirp_mass"]
        + math.sqrt(1.0 - correlation**2) * standard["mass_ratio"]
    )
    correlation = SPIN_CORRELATION
    deviations["spin_2"] = (
        correlation * standard["spin_1"]
        + math.sqrt(1.0 - correlation**2) * standard["spin_2"]
    )
    draws = {
        name: centre[name] + widths[name] * deviations[name] for name in SAMPLED_NAMES
    }
    # * Sky offsets live in the tangent plane: the right ascension scales by 1/cos(dec).
    draws["right_ascension"] = centre["right_ascension"] + (
        widths["right_ascension"]
        * deviations["right_ascension"]
        / math.cos(centre["declination"])
    )
    # * The independent normals are the whitened parameters of the log-likelihood.
    draws["whitened_square"] = sum(values**2 for values in standard.values())
    return draws


def inside_prior(draws: dict[str, np.ndarray]) -> np.ndarray:
    """Return which draws lie inside the run 2 prior."""
    with np.errstate(invalid="ignore", divide="ignore"):
        primary = primary_mass(draws["chirp_mass"], draws["mass_ratio"])
        secondary = draws["mass_ratio"] * primary
    return (
        (draws["mass_ratio"] > 0.0)
        & (primary >= 5.0)
        & (primary <= 100.0)
        & (secondary >= 1.0)
        & (secondary <= np.minimum(80.0, primary))
        & (np.abs(draws["spin_1"]) <= 1.0)
        & (np.abs(draws["spin_2"]) <= 1.0)
        & (draws["distance"] > 0.0)
        & (draws["distance"] <= 1.0)
        & (draws["inclination"] >= 0.0)
        & (draws["inclination"] <= math.pi)
        & (np.abs(draws["declination"]) <= math.pi / 2.0)
    )


def draw_inside_prior(
    rng: np.random.Generator,
    centre: dict[str, float],
    widths: dict[str, float],
    count: int,
) -> dict[str, np.ndarray]:
    """Draw ``count`` samples inside the prior by rejection."""
    kept: list[dict[str, np.ndarray]] = []
    total = 0
    while total < count:
        batch = draw_batch(rng, centre, widths, max(4 * (count - total), 1_000))
        mask = inside_prior(batch)
        kept.append({name: values[mask] for name, values in batch.items()})
        total += int(mask.sum())
    return {
        name: np.concatenate([part[name] for part in kept])[:count] for name in kept[0]
    }


def draw_source(
    rng: np.random.Generator, source: SourceSpec, count: int
) -> dict[str, np.ndarray]:
    """Draw the samples of a source, with its second sky mode or polarisation split."""
    second_count = round(source.second_sky_fraction * count)
    draws = draw_inside_prior(rng, source.centre, source.widths, count - second_count)
    if second_count:
        second_centre = dict(source.centre)
        second_centre["right_ascension"], second_centre["declination"] = (
            ecliptic_antipode(
                source.centre["right_ascension"], source.centre["declination"]
            )
        )
        second = draw_inside_prior(rng, second_centre, source.widths, second_count)
        draws = {name: np.concatenate([draws[name], second[name]]) for name in draws}
    split_count = round(source.polarisation_split_fraction * count)
    # ? The waveform is invariant under psi to psi + pi, so a sampler can visit both.
    draws["polarisation"][:split_count] += math.pi
    order = rng.permutation(count)
    return {name: values[order] for name, values in draws.items()}


def posterior_table(draws: dict[str, np.ndarray], spec: SubmissionSpec) -> np.ndarray:
    """Return the structured array of the draws of one source."""
    count = len(draws["mass_ratio"])
    primary = primary_mass(draws["chirp_mass"], draws["mass_ratio"])
    loglikelihood = -0.5 * draws["whitened_square"] + spec.loglikelihood_offset
    values = {
        "primary_mass_det_frame": primary,
        "secondary_mass_det_frame": draws["mass_ratio"] * primary,
        "spin_1": draws["spin_1"],
        "spin_2": draws["spin_2"],
        "f_ref": draws["f_ref"],
        "inclination": draws["inclination"],
        "polarisation": np.mod(draws["polarisation"], TWO_PI),
        "phase_tref": np.mod(draws["phase"], TWO_PI),
        "luminosity_distance": draws["distance"],
        "right_ascension": np.mod(draws["right_ascension"], TWO_PI),
        "declination": draws["declination"],
        "loglikelihood": loglikelihood,
        "logprior": np.zeros(count),
    }
    written_names = [
        FIELD_ALIASES.get(name, name) if spec.aliases else name
        for name in POSTERIOR_FIELDS
    ]
    table = np.zeros(count, dtype=[(name, "<f8") for name in written_names])
    for name, written in zip(POSTERIOR_FIELDS, written_names, strict=True):
        table[written] = values[name]
    return table


# * Building the sources of one submission with their planted problems


def false_source() -> SourceSpec:
    """Return the source at 0.0042 Hz that matches no injection (problem 6)."""
    centre = {
        "chirp_mass": 40.0,
        "mass_ratio": 0.85,
        "spin_1": 0.1,
        "spin_2": 0.0,
        "f_ref": FALSE_SOURCE_FREQUENCY,
        "inclination": 1.0,
        "polarisation": 1.0,
        "phase": 2.0,
        "distance": 0.3,
        "right_ascension": 2.0,
        "declination": 0.3,
    }
    return SourceSpec(
        injection_id=None,
        centre=centre,
        widths=base_widths(centre),
        label="false source",
        problems=["matches no injection"],
    )


def plant_problems(source: SourceSpec, spec: SubmissionSpec) -> None:
    """Apply the planted problems that belong to this source and submission."""
    injection_id = source.injection_id
    widths = source.widths
    if spec.name == "pipeline_c" and injection_id == 1:
        # * Problem 1: distance and inclination 2.5 widths away from the others.
        source.centre["distance"] += 2.5 * widths["distance"]
        source.centre["inclination"] += 2.5 * widths["inclination"]
        source.problems.append("shifted distance and inclination")
    if spec.name == "pipeline_b" and injection_id == 0:
        # * Problem 2: the primary spin sits at 0.9, so the bound at 1 cuts it.
        source.centre["spin_1"] = 0.9
        source.problems.append("primary spin railing at 1")
    if spec.name == "pipeline_a" and injection_id == 3:
        # * Problem 3: 30 per cent of the draws in a second sky mode.
        source.second_sky_fraction = 0.3
        source.problems.append("bimodal sky")
    if spec.name == "pipeline_b" and injection_id == 2:
        # * Problem 4: every width doubled.
        source.widths = {name: 2.0 * width for name, width in widths.items()}
        source.problems.append("doubled widths")
    if spec.name == "pipeline_c" and injection_id == 4:
        # * Problem 7: 40 per cent of the draws at psi + pi.
        source.polarisation_split_fraction = 0.4
        source.problems.append("polarisation split at psi + pi")


def build_sources(
    injections: dict[str, np.ndarray], spec: SubmissionSpec, submission_index: int
) -> list[SourceSpec]:
    """Return the sources of one submission, with the problems planted in it."""
    sources: list[SourceSpec] = []
    centres = injection_centres(injections)
    for injection_id, base_centre in zip(
        injections["ID"].tolist(), centres, strict=True
    ):
        if injection_id == spec.missed_injection:
            # * Problem 5: the pipeline missed this source.
            continue
        widths = base_widths(base_centre)
        shared_rng = np.random.default_rng(
            np.random.SeedSequence([SEED, 2, injection_id])
        )
        own_rng = np.random.default_rng(
            np.random.SeedSequence([SEED, 3, submission_index, injection_id])
        )
        offsets = SHARED_OFFSET_SCALE * shared_rng.standard_normal(
            len(SAMPLED_NAMES)
        ) + SUBMISSION_OFFSET_SCALE * own_rng.standard_normal(len(SAMPLED_NAMES))
        source = SourceSpec(
            injection_id=injection_id,
            centre=shifted_centre(base_centre, widths, offsets),
            widths=widths,
            label=f"injection {injection_id}",
        )
        plant_problems(source, spec)
        sources.append(source)
    if spec.name == "pipeline_b":
        sources.append(false_source())
    return sources


def known_injection_label(source: SourceSpec, spec: SubmissionSpec) -> str:
    """Return the text that a pipeline records as the injection of a source."""
    if source.injection_id is None:
        return "none"
    recorded = source.injection_id
    if spec.swapped_labels is not None and recorded in spec.swapped_labels:
        # * Problem 8: the labels of two sources are swapped.
        recorded = sum(spec.swapped_labels) - recorded
    if spec.label_style == "source_prefix":
        return f"source_{recorded}"
    if spec.label_style == "float_text":
        return f"{recorded}.0"
    return str(recorded)


# * Writing the layout: the index file and the posterior file of a submission


def detection_dtype(spec: SubmissionSpec) -> np.dtype:
    """Return the dtype of ``sources/detection``: fixed bytes or strings."""
    if spec.string_kind == "fixed":
        return np.dtype(
            [
                ("source_id", "S13"),
                ("posterior_file", "S150"),
                ("known_injection", "S10"),
                ("detection_statistic", "<f8"),
                ("quality_flag", "<f8"),
                ("comment", "<f8"),
            ]
        )
    text = h5py.string_dtype()
    return np.dtype(
        [
            ("source_id", text),
            ("posterior_file", text),
            ("known_injection", text),
            ("detection_statistic", "<f8"),
            ("quality_flag", "<i8"),
            ("comment", text),
        ]
    )


def write_detection_table(
    path: Path, spec: SubmissionSpec, rows: list[DetectionRow], posterior_path: str
) -> None:
    """Write the index file with the dataset ``sources/detection``."""
    fixed = spec.string_kind == "fixed"
    table = np.zeros(len(rows), dtype=detection_dtype(spec))
    for position, row in enumerate(rows):
        table[position] = (
            row.source_id.encode() if fixed else row.source_id,
            posterior_path.encode() if fixed else posterior_path,
            row.known_injection.encode() if fixed else row.known_injection,
            row.detection_statistic,
            1.0 if fixed else 0,
            math.nan if fixed else "",
        )
    with h5py.File(path, "w") as file:
        file.create_dataset("sources/detection", data=table, dtype=table.dtype)


def write_posterior_file(path: Path, posteriors: dict[str, np.ndarray]) -> None:
    """Write one structured dataset per source id into a posterior file."""
    with h5py.File(path, "w") as file:
        for source_id, table in posteriors.items():
            file.create_dataset(source_id, data=table)


def write_submission(
    output_directory: Path,
    spec: SubmissionSpec,
    sources: list[SourceSpec],
    submission_index: int,
) -> tuple[list[SourceSpec], list[str]]:
    """Write the index file and the posterior file of one submission.

    Returns the sources in file order and their ids.
    """
    folder = output_directory / spec.name
    posterior_folder = folder / f"{spec.name}_SOBHB_posteriordir"
    posterior_folder.mkdir(parents=True, exist_ok=True)
    posterior_name = f"{spec.name}_SOBHB_posteriors_0.h5"
    order_rng = np.random.default_rng(
        np.random.SeedSequence([SEED, 4, submission_index])
    )
    # * The order of the sources differs between submissions, as in real files.
    ordered = [sources[position] for position in order_rng.permutation(len(sources))]
    posteriors: dict[str, np.ndarray] = {}
    rows: list[DetectionRow] = []
    for position, source in enumerate(ordered):
        source_id = f"{position:05d}_{order_rng.integers(1000, 10000)}"
        draw_rng = np.random.default_rng(
            np.random.SeedSequence([SEED, 5, submission_index, position])
        )
        posteriors[source_id] = posterior_table(
            draw_source(draw_rng, source, spec.draws), spec
        )
        rows.append(
            DetectionRow(
                source_id,
                known_injection_label(source, spec),
                8.0 + 12.0 * float(order_rng.random()),
            )
        )
    write_posterior_file(posterior_folder / posterior_name, posteriors)
    write_detection_table(
        folder / f"{spec.name}_SOBHB.h5",
        spec,
        rows,
        f"{posterior_folder.name}/{posterior_name}",
    )
    return ordered, list(posteriors)


def print_summary(
    spec: SubmissionSpec, sources: list[SourceSpec], source_ids: list[str], path: Path
) -> None:
    """Print one line per source of a submission, read back from its posterior file."""
    print(
        f"{spec.name}: {len(sources)} sources, {spec.draws} draws each,"
        f" {spec.string_kind}-length strings"
    )
    posterior_path = path / spec.name / f"{spec.name}_SOBHB_posteriordir"
    with h5py.File(posterior_path / f"{spec.name}_SOBHB_posteriors_0.h5", "r") as file:
        for source, source_id in zip(sources, source_ids, strict=True):
            frequency_millihertz = 1e3 * float(np.median(file[source_id]["f_ref"]))
            note = f"  [{'; '.join(source.problems)}]" if source.problems else ""
            line = f"  {source_id}  {source.label:<14}"
            print(f"{line} f_ref {frequency_millihertz:8.4f} mHz{note}")


def main() -> None:
    """Write the stand-in submissions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    injections = read_injections(arguments.catalogue)
    for submission_index, spec in enumerate(SUBMISSIONS):
        sources = build_sources(injections, spec, submission_index)
        sources, source_ids = write_submission(
            arguments.output, spec, sources, submission_index
        )
        print_summary(spec, sources, source_ids, arguments.output)


if __name__ == "__main__":
    main()
