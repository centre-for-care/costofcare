"""Build the monthly CPIH index from the February 2023 ONS release."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
INPUT = Path("data/inflation/cpih_uk_88_23.csv")
ONS = ("https://www.ons.gov.uk/generator?format=csv&uri="
       "%2Feconomy%2Finflationandpriceindices%2Ftimeseries%2Fl522%2Fmm23%2Fprevious%2Fv90")


def prepare(raw):
    rows = ["date,cpih"]
    for period, value in csv.reader(StringIO(raw.decode("utf-8-sig"))):
        month = re.fullmatch(r"(\d{4}) ([A-Z]{3})", period)
        if month is None:
            continue
        # The analysis input retained three decimal places for this observation.
        if period == "2021 DEC":
            if value != "114.7":
                raise ValueError("Unexpected December 2021 value in the ONS vintage.")
            value = "114.682"
        year, name = month.groups()
        rows.append(f"{name.title()}-{year[-2:]},{float(value):g}")
    output = ("\n".join(rows) + "\n").encode("ascii")
    manifest = ROOT / "src/stage_0_preprocess/inputs.sha256"
    expected, = (line.split()[0] for line in manifest.read_text().splitlines()
                 if line.split()[1] == INPUT.as_posix())
    if sha256(output).hexdigest() != expected:
        raise ValueError("CPIH differs from the expected checksum. Use the February 2023 ONS vintage (v90).")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a downloaded ONS v90 CSV instead of fetching it.")
    parser.add_argument("--output", type=Path, default=ROOT / INPUT)
    args = parser.parse_args()
    if args.source is None:
        agent = "costofcare-analysis/1.0 (github.com/centre-for-care/costofcare)"
        request = Request(ONS, headers={"User-Agent": agent})
        with urlopen(request, timeout=60) as response:
            raw = response.read()
    else:
        raw = args.source.read_bytes()
    data = prepare(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        verified = Path(stage) / "verified.csv"
        verified.write_bytes(data)
        verified.replace(args.output)
    print(f"Verified 421 monthly CPIH values and wrote {args.output}")


if __name__ == "__main__":
    main()
