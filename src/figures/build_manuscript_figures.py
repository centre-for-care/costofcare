"""Build all 27 manuscript figures from TikZ source and numerical inputs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimation.refit_appendix import SURVEY_FIGURES, refit_appendix
from figures import plot_subgroup_effects, recreate_appendix_income, reproduce_published_effects
from figures.donor_pool_figures import draw_profiles
from figures.income_draw_figure import draw_income_draws
from figures.plot_equivalised_income import draw_equivalised_income
from figures.survey_figures import draw_did, draw_survey
from shared.paths import PROJECT_ROOT
from shared.result_figures import draw_result_grid


TRAJECTORIES = {
    "S2": ("w_treats_synths_hh_and_ind_inc_deflated.pdf", "3"),
    "S10": ("w_treats_synths_hh_and_ind_inc_deflated_mf.pdf", "S9"),
    "S12": ("w_treats_synths_hh_and_ind_inc_deflated_wnw.pdf", "S11"),
    "S14": ("w_treats_synths_hh_and_ind_inc_deflated_256465.pdf", "S13"),
    "S21": ("w_treats_synths_hh_and_ind_inc_deflated_3pt.pdf", "S15"),
    "S22": ("w_treats_synths_hh_and_ind_inc_deflated_5pt.pdf", "S16"),
}


def draw_schematic(figures_dir):
    """Compile the original inline TikZ drawing with its standalone Helvetica preamble."""
    source = Path(__file__).with_name("income_gap_schematic.tex")
    with TemporaryDirectory(dir=figures_dir) as build_dir:
        build = Path(build_dir)
        shutil.copyfile(source, build / source.name)
        # pdfTeX uses the date in both PDF metadata and its document ID.
        env = {**os.environ, "SOURCE_DATE_EPOCH": "1796684066", "FORCE_SOURCE_DATE": "1", "TZ": "UTC"}
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name],
                             cwd=build, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode:
            raise RuntimeError(f"Could not compile {source.name}:\n{run.stdout[-2000:]}")
        shutil.copyfile(build / source.with_suffix(".pdf").name, figures_dir / source.with_suffix(".pdf").name)


def figure_names():
    names = {"1": "income_gap_schematic.pdf", "2": "eda_figure.pdf",
             "S1": "baseline_and_simulation_log_scale.pdf", "S7": "w_diffs_hh_inc_deflated_eq.pdf",
             "S18": "styled_effect_draws_gbp.pdf", "S23": "did.pdf"}
    names.update(reproduce_published_effects.FIGURES)
    for mapping in (recreate_appendix_income.FIGURES, plot_subgroup_effects.FIGURES, TRAJECTORIES):
        names.update({number: entry[0] for number, entry in mapping.items()})
    return names


def draw_synthetic_controls(primary, additional, survey_estimates, figures, tables, selected):
    seed = reproduce_published_effects.SEED
    if selected.intersection(reproduce_published_effects.FIGURES):
        reproduce_published_effects.draw_effects(primary, figures, tables, seed=seed, numbers=selected)
    for number, (name, panels) in recreate_appendix_income.FIGURES.items():
        if number in selected:
            inputs = survey_estimates if number in SURVEY_FIGURES else additional
            recreate_appendix_income.draw_appendix_figure(number, name, panels, inputs, figures, tables, seed=seed)
    if "S7" in selected and not draw_equivalised_income(additional, figures, tables, seed=seed):
        raise FileNotFoundError("The four equivalised-income gap matrices for Figure S7 are required.")
    if selected.intersection(plot_subgroup_effects.FIGURES):
        plot_subgroup_effects.draw_subgroups(primary, figures, tables, seed=seed, numbers=selected)
    for number, (name, effect) in TRAJECTORIES.items():
        if number not in selected:
            continue
        if effect in plot_subgroup_effects.FIGURES:
            groups = plot_subgroup_effects.FIGURES[effect][1]
            series = plot_subgroup_effects.subgroup_panels(groups)
        else:
            series = reproduce_published_effects.panel_groups(effect)
        draw_result_grid(primary, figures, name, series, kind="trajectory", columns=3 if effect == "S13" else 2)


def release_files():
    lines = Path(__file__).with_name("manuscript_figures.sha256").read_text().splitlines()
    return {filename: checksum for checksum, filename in (line.split() for line in lines)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = figure_names()
    parser.add_argument("--figures", nargs="+", choices=names, help="Build specific paper figures (defaults to all 27)")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project containing the analytical inputs")
    parser.add_argument("--output-dir", type=Path, help="Figure destination (default: outputs/figures under root)")
    parser.add_argument("--tables-dir", type=Path, help="Numerical figure exports (default: outputs/tables under root)")
    parser.add_argument("--primary-estimates", type=Path, help="Four-band baseline and subgroup case-level matrices")
    parser.add_argument("--additional-estimates", type=Path, help="Alternative specification case-level matrices")
    parser.add_argument("--survey-estimates", type=Path,
                        help="Already refitted UKHLS gap matrices for S5, S6, S19 and S20. "
                             "By default, fit these figures directly from the survey waves.")
    parser.add_argument("--profiles-dir", type=Path, help="Directory with baseline/ and simulation/longsim/ profiles")
    parser.add_argument("--draws-dir", type=Path, help="Directory with the 500 individual-income draw matrices")
    parser.add_argument("--model-inputs", type=Path, help="Directory with the eight native Stata DiD event CSVs")
    parser.add_argument("--check", action="store_true", help="Require the publication PDF hashes before installing files")
    args = parser.parse_args()
    root = args.root.resolve()
    additional = args.additional_estimates or root / "data/estimates/additional"
    primary = args.primary_estimates or root / "data/estimates/primary"
    figures_dir = args.output_dir or root / "outputs/figures"
    tables_dir = args.tables_dir or root / "outputs/tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    selected = set(args.figures or names)
    released = release_files()
    if set(names.values()) != set(released):
        raise RuntimeError("Figure inventory and release digests disagree")
    expected = {names[n]: released[names[n]] for n in selected}
    # Stage on the destination filesystems so a missing input cannot install a partial set.
    with (
        TemporaryDirectory(dir=figures_dir) as f,
        TemporaryDirectory(dir=tables_dir) as t,
        TemporaryDirectory() as scratch,
    ):
        figures, tables = Path(f), Path(t)
        survey_estimates = args.survey_estimates
        if selected.intersection(SURVEY_FIGURES) and survey_estimates is None:
            survey_estimates = refit_appendix(root, scratch, selected)
        if "1" in selected:
            draw_schematic(figures)
        if "2" in selected:
            draw_survey(root / "data/cleaned/generated_new.dta", figures, tables)
        draw_synthetic_controls(primary, additional, survey_estimates, figures, tables, selected)
        if "S1" in selected:
            draw_profiles([args.profiles_dir or root / "data/profiles"], figures)
        if "S18" in selected:
            draw_income_draws(additional / "w_diffs_ind_inc_deflated_hi.csv", args.draws_dir or root / "data/draws",
                              figures / "styled_effect_draws_gbp.pdf")
        if "S23" in selected:
            draw_did(args.model_inputs or root / "data/models", figures / "did.pdf")
        actual = {pdf.name: sha256(pdf.read_bytes()).hexdigest() for pdf in figures.glob("*.pdf")}
        if actual.keys() != expected.keys():
            raise RuntimeError(f"Unexpected figure inventory. Missing: {sorted(expected.keys() - actual.keys())}; "
                               f"extra: {sorted(actual.keys() - expected.keys())}")
        if args.check:
            differences = [name for name in expected if actual[name] != expected[name]]
            if differences:
                raise ValueError(f"PDFs differ from the manuscript release: {', '.join(differences)}")
        for folder, destination in [(figures, figures_dir), (tables, tables_dir)]:
            for file in sorted(folder.iterdir()):
                file.replace(destination / file.name)
    print(f"Generated {len(expected)} manuscript figures in {figures_dir}")


if __name__ == "__main__":
    main()
