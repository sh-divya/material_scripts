import smact
from pymatgen.core import Composition
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd
import smact.screening


BASE_PATH = Path(__file__).parent.parent
DATA_PATH = BASE_PATH / "data"

pd.set_option("display.max_rows", None)


def smact_filter(comp):
    comp_dix = comp.get_el_amt_dict()
    els, counts = zip(*[(k, v) for k, v in comp_dix.items()])
    els = [smact.Element(e) for e in els]
    counts = [[int(c)] for c in counts]
    valid = smact.screening.smact_filter(els=els, stoichs=counts)
    return len(valid) > 0


def expand_lattice(sample):
    lat = [float(i.strip(" ").strip("()")) for i in sample["lattice"].split(",")]
    return lat

def expand_readable(sample):
    parts = sample.split(";")
    return parts[0], parts[1], parts[2], parts[-1]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--csv_file")
    parser.add_argument("--smact_filter", action="store_true")
    parser.add_argument("--target", default="Eform")
    parser.add_argument("--num", type=int, default=None)
    parser.add_argument("--random", action="store_true")

    args = parser.parse_args()
    csv_path = DATA_PATH / args.csv_file
    smact_flag = args.smact_filter
    try:
        data = pd.read_csv(csv_path, usecols=["readable", "energies"])
    except ValueError:
        data = pd.read_csv(csv_path, usecols=["samples_readable", "scores"])
        data["readable"] = data["samples_readable"]
        data["energies"] = data["scores"]
        data = data.drop(columns=["samples_readable", "scores"])
    data = data.sort_values(by="energies")
    data[args.target] = data["energies"]
    # print(data.head())
    data[["Stage", "SG", "Composition", "lattice"]] = data.apply(lambda x: expand_readable(x["readable"]), axis=1, result_type="expand")
    data["SG"] = data.apply(lambda x: int(x["SG"].split("|")[0]), axis=1)

    data[["a", "b", "c", "alpha", "beta", "gamma"]] = data.apply(
        expand_lattice, axis=1, result_type="expand"
    )
    # print(data[["a", "b", "c", "alpha", "beta", "gamma"]].iloc[: args.num])
    data = data.drop(columns=["readable", "Stage", "lattice", "energies"])
    if args.num is not None:
        if args.random:
            # out = data.iloc[: args.num * 10]
            out = data.sample(n=args.num, axis=0)
        else:
            out = data.iloc[: args.num]
        out.to_csv(DATA_PATH / f"sorted_{args.csv_file}")
    else:
        data.to_csv(DATA_PATH / f"sorted_{args.csv_file}")
    if smact_flag:
        data["comp"] = data["Composition"].map(Composition)
        data["SMACT"] = data["comp"].map(smact_filter)
        data = data[data["SMACT"]]
        data = data.drop(columns=["comp", "SMACT"])
        if args.num is not None:
            if args.random:
                # out = data.iloc[: args.num * 10]
                out = data.sample(n=args.num, axis=0)
            else:
                out = data.iloc[: args.num]
            out.to_csv(DATA_PATH / f"filter_{args.csv_file}")
        else:
            data.to_csv(DATA_PATH / f"filter_{args.csv_file}")
