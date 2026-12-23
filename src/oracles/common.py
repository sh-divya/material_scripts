import math


def get_relaxed_structures(oracle, structs, verbosity):
    rel_str = []
    for s in structs:
        if s is not None:
            try:
                rs = oracle.relax(s, verbosity)
            except:
                rs = None
            rel_str.append(rs)
        else:
            rel_str.append(None)
    return rel_str


def get_delta_target(oracle, structs, true_val=None):
    """Rank valid predictions by reference error, or by their minimum."""
    pred_vals = [oracle.predict(s) if s is not None else None for s in structs]
    valid = [(i, value) for i, value in enumerate(pred_vals)
             if value is not None and math.isfinite(value)]
    valid_indices = {i for i, _ in valid}
    pred_vals = [value if i in valid_indices else None
                 for i, value in enumerate(pred_vals)]
    if not valid:
        return [], pred_vals
    if true_val is None or not math.isfinite(true_val):
        true_val = min(value for _, value in valid)
    delta = [(i, abs(value - true_val)) for i, value in valid]
    return delta, pred_vals
