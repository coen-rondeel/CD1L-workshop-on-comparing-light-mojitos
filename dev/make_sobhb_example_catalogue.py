"""Write a fictitious SOBHB injection catalogue for the example notebook.

The catalogue holds six stellar-origin black hole binaries (SOBHBs) in the layout of
the processed Mojito Light catalogues: the group ``Binaries`` with one dataset per field
and the attribute ``unit``, and the group ``Metadata`` with the description of the file.
The values were set by hand inside the run 2 prior and describe no LISA data set. They
feed ``dev/make_sobhb_standins.py``, which draws the stand-in submissions around them.
For development only.

The values look as they do for reasons that the stand-in generator needs:

- Injections 0 and 2 lie near q = m2/m1 = 1, so that their mass-ratio posteriors rail at
  the prior edge q <= 1.
- Injection 4 has a chirp mass near 75 solar masses, where the prior m1 <= 100 and
  m2 <= 80 leaves only q in [0.741, 0.867].
- Injections 1 and 5, and injections 0 and 2, form two pairs close in frequency, which
  exercises the nearest and the second-nearest ratio of the source matching. The false
  source of the generator at 0.0042 Hz lies below every injection.
- The distances stay below about 0.5 Gpc and the inclinations between 1.0 and 2.0 rad,
  so that only the planted problems of the generator reach the prior bounds. The run 2
  prior is 0 < distance <= 1 Gpc, inclination in [0, pi], |spin| <= 1, m1 in [5, 100]
  and m2 in [1, min(80, m1)] in solar masses.
- The IDs are 0 to 5 because the generator plants its problems by injection ID.

The script checks that every injection lies inside the run 2 prior before it writes, and
stops with an error if one does not. Run it in the workshop environment:

    uv run python dev/make_sobhb_example_catalogue.py
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

WORKSHOP_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    WORKSHOP_DIRECTORY / "data" / "catalogues" / "sobhb_example_catalogue.hdf5"
)

# * Bounds of the run 2 prior, in the units of the catalogue (solar masses, Mpc, rad).
PRIMARY_MASS_RANGE = (5.0, 100.0)
SECONDARY_MASS_RANGE = (1.0, 80.0)  # the secondary also stays below the primary
MAXIMUM_DISTANCE = 1000.0
MAXIMUM_ABSOLUTE_SPIN = 1.0

METADATA = {
    "Description": (
        "Fictitious SOBHB injections for the example notebook of the CD1L workshop. "
        "The values were set by hand inside the run 2 prior and describe no LISA "
        "data set."
    ),
    "SourceType": "SOBHB",
    "NumberBinaries": 6,
    "SkyCoordinateSystem": "ICRS",
    "Version": "example 1",
    # ? A fixed date keeps the file reproducible.
    "DateCreation": "2026-12-04",
}


class FieldSpec(NamedTuple):
    """The unit and the values of one catalogue field, one value per injection."""

    unit: str
    values: tuple[float, ...]


# * Hand-set values, one column per injection ID 0 to 5.
INJECTED_FIELDS: dict[str, FieldSpec] = {
    "PrimaryMassSSBFrame": FieldSpec("solMass", (31.0, 42.0, 47.0, 22.0, 96.0, 36.0)),
    "SecondaryMassSSBFrame": FieldSpec("solMass", (29.6, 24.5, 43.9, 13.0, 77.0, 18.5)),
    "PrimarySpinCompZ": FieldSpec("", (0.10, -0.15, 0.20, 0.00, 0.05, -0.10)),
    "SecondarySpinCompZ": FieldSpec("", (-0.05, 0.10, 0.05, -0.20, 0.15, 0.00)),
    "GW22FrequencySSBFrame": FieldSpec(
        "Hz", (0.011840, 0.006410, 0.011815, 0.008930, 0.005150, 0.006412)
    ),
    "InclinationAngle": FieldSpec("rad", (1.00, 1.05, 2.00, 1.40, 1.20, 1.90)),
    "PolarisationAngle": FieldSpec("rad", (0.40, 1.20, 2.50, 0.90, 1.70, 2.90)),
    "LuminosityDistance": FieldSpec("Mpc", (410.0, 350.0, 300.0, 260.0, 480.0, 450.0)),
    "RightAscension": FieldSpec("rad", (1.10, 4.20, 2.75, 5.60, 0.45, 3.30)),
    "Declination": FieldSpec("rad", (0.35, -0.60, 0.10, 0.85, -0.25, 1.05)),
}


def build_binaries() -> dict[str, tuple[str | None, np.ndarray]]:
    """Return the fields of the group ``Binaries`` as name -> (unit, values).

    The unit is None for the integer ``ID``, which carries no ``unit`` attribute.
    """
    # * The number of injections follows from the first field.
    count = len(next(iter(INJECTED_FIELDS.values())).values)
    binaries: dict[str, tuple[str | None, np.ndarray]] = {
        "ID": (None, np.arange(count, dtype=np.int64))
    }
    for name, spec in INJECTED_FIELDS.items():
        values = np.array(spec.values, dtype=np.float64)
        binaries[name] = (spec.unit, values)
        if name == "GW22FrequencySSBFrame":
            # ? A circular binary radiates its dominant harmonic at twice the orbital
            # ? frequency (Peters and Mathews 1963), so the orbital one is computed.
            binaries["OrbitalFrequencySSBFrame"] = ("Hz", values / 2.0)
    return binaries


def prior_violations(binaries: dict[str, tuple[str | None, np.ndarray]]) -> list[str]:
    """Return one message per bound of the run 2 prior that an injection breaks."""
    values = {name: column for name, (_, column) in binaries.items()}
    primary = values["PrimaryMassSSBFrame"]
    secondary = values["SecondaryMassSSBFrame"]
    inside = {
        "primary mass in [5, 100]": (primary >= PRIMARY_MASS_RANGE[0])
        & (primary <= PRIMARY_MASS_RANGE[1]),
        "secondary mass in [1, min(80, primary mass)]": (
            secondary >= SECONDARY_MASS_RANGE[0]
        )
        & (secondary <= np.minimum(SECONDARY_MASS_RANGE[1], primary)),
        "primary spin |chi| <= 1": np.abs(values["PrimarySpinCompZ"])
        <= MAXIMUM_ABSOLUTE_SPIN,
        "secondary spin |chi| <= 1": np.abs(values["SecondarySpinCompZ"])
        <= MAXIMUM_ABSOLUTE_SPIN,
        "luminosity distance in (0, 1000] Mpc": (values["LuminosityDistance"] > 0.0)
        & (values["LuminosityDistance"] <= MAXIMUM_DISTANCE),
        "inclination in [0, pi]": (values["InclinationAngle"] >= 0.0)
        & (values["InclinationAngle"] <= np.pi),
        "declination in [-pi/2, pi/2]": np.abs(values["Declination"]) <= np.pi / 2.0,
    }
    return [
        f"injection {injection_id}: {bound}"
        for bound, mask in inside.items()
        for injection_id in values["ID"][~mask].tolist()
    ]


def write_catalogue(
    path: Path, binaries: dict[str, tuple[str | None, np.ndarray]]
) -> None:
    """Write the groups ``Binaries`` and ``Metadata`` of the catalogue to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        group = file.create_group("Binaries")
        for name, (unit, values) in binaries.items():
            dataset = group.create_dataset(name, data=values, track_times=False)
            if unit is not None:
                dataset.attrs["unit"] = unit
        metadata = file.create_group("Metadata")
        for key, value in METADATA.items():
            metadata.attrs[key] = value


def main() -> None:
    """Check the injections against the run 2 prior and write the catalogue."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    binaries = build_binaries()
    violations = prior_violations(binaries)
    if violations:
        raise SystemExit(
            "Injections outside the run 2 prior:\n  " + "\n  ".join(violations)
        )
    if len(binaries["ID"][1]) != METADATA["NumberBinaries"]:
        raise SystemExit("The number of injections differs from NumberBinaries.")
    write_catalogue(arguments.output, binaries)
    print(f"Wrote {len(binaries['ID'][1])} injections to {arguments.output}")


if __name__ == "__main__":
    main()
