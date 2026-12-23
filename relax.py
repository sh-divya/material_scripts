import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", RuntimeWarning)

from src.utils.io import (
    sample_candidates,
    save_results,
    get_saved_results,
)

from src.utils.pyxgen import struct_generator
# from src.utils.post import target_parity, plot_candidates
from src.oracles.mlff import MLOracle
from src.oracles.common import get_delta_target, get_relaxed_structures

# from pymatgen.core import Structure
import pyxtal
import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from tqdm import tqdm
from yaml import safe_load

BASE_PATH = Path(__file__).parent
CONFIG_PATH = BASE_PATH / "config" / "relax"


@hydra.main(version_base=None, config_path=str(CONFIG_PATH), config_name="mlff")
def relax(cfg: DictConfig):
    # Convert config and extract main components
    cfg = OmegaConf.to_container(cfg)
    print("Job Config:")
    print("-----------")
    print(cfg)
    print("-----------")

    data, relcfg, gen = cfg["data"], cfg["relax"], cfg.get("pyxtal", None)
    do_relax = relcfg.get("enabled", True)
    try:
        ngen = gen.get("ngen", 1)
    except AttributeError:
        ngen = 1

    # Initialize configuration variables
    wyckoff = bool(gen and gen.get("wyckoff", False))
    verbose = relcfg.get("verbose", False)
    target = data["target"]
    start_idx = int(data.get("start", 0))
    data["start"] = start_idx

    # Set up file path and naming
    fptr = cfg["name"]
    # print(fptr, 1)
    v = "_verbose" if verbose else ""
    w = "_wyck" if wyckoff else ""

    # Sample and oracle initialization
    samples, has_true_val = sample_candidates(
        BASE_PATH / "data" / data["src"],
        num=data.get("nsamples"),
        start=start_idx,
        random=data.get("random", False),
        gen=bool(gen),
        target=target,
    )

    num = len(samples)
    # print(num)
    # raise Exception
    start_str = f"start{start_idx}-" if start_idx else ""
    fptr = (
        f"{fptr}_{start_str}{num}_ngen{ngen}_steps{relcfg['rel_iter']}_{relcfg['mlff']}{w}{v}.csv"
    ) if do_relax else f"{fptr}_{start_str}{num}_ngen{ngen}_init{w}.csv"
    # print(fptr, 2)
    oracle = MLOracle(relcfg["mlff"], target, relcfg["rel_iter"]) if do_relax else None

    wyck_dic = None
    if wyckoff:
        with (CONFIG_PATH / "wyckoff.yaml").open() as stream:
            wyck_dic = safe_load(stream)

    nresults = ngen if verbose or not do_relax else 1
    rel_structs, rel_targets, pyx_times = get_saved_results(fptr, target, nresults, num)

    # Process each sample
    for i, sample in tqdm(enumerate(samples), total=num):
        if gen:
            sample["structs"], times = struct_generator(sample["state"], ngen, wyck_dic)
        else:
            times = [None] * len(sample["structs"])

        if not do_relax:
            rel_structs[i, :] = [
                s.to(fmt="cif") if s is not None else ""
                for s in sample["structs"]
            ]
            pyx_times[i, :] = times
            save_results(cfg, rel_structs, rel_targets, pyx_times, fptr)
            print(f"Saved sample #{start_idx + i}")
            continue

        relstr = get_relaxed_structures(oracle, sample['structs'], verbosity=verbose)
        pyx_str = [s.to(fmt="cif") if s is not None else "" for s in relstr]

        true_val = sample["target"] if has_true_val else None
        delta_target, pred_target = get_delta_target(oracle, relstr, true_val)
        if not verbose:
            if delta_target:
                d, _ = min(delta_target, key=lambda x: x[1])
                pyx_str = [pyx_str[d]]
                pred_target = [pred_target[d]]
                times = [times[d]]
            else:
                pyx_str, pred_target, times = [""], [None], [None]
        rel_structs[i, :] = pyx_str[:]
        rel_targets[i] = pred_target
        pyx_times[i, :] = times[:]
        save_results(cfg, rel_structs, rel_targets, pyx_times, fptr)

        print(f"Saved sample #{start_idx + i}")
    samples = save_results(cfg, rel_structs, rel_targets, pyx_times, fptr)


if __name__ == "__main__":
    relax()
