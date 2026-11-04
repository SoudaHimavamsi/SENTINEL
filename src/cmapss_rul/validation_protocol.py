import numpy as np

DEFAULT_CUTOFF_FRACTIONS = (0.50, 0.60, 0.70, 0.80, 0.90)

def multi_cutoff_validation_indices(unit_ids, end_cycles, cutoff_fractions=DEFAULT_CUTOFF_FRACTIONS):
    """Select deterministic pre-failure windows per engine using actual cycle numbers.

    Returns indices into the validation window arrays and uncapped RUL targets
    computed as engine_max_cycle - selected_window_end_cycle. Cutoff fractions
    are fractions of each engine's observed full trajectory duration. For each
    fraction, the closest available window at or before that cycle is selected.
    Duplicate selections are removed.
    """
    unit_ids = np.asarray(unit_ids, dtype=np.int64).reshape(-1)
    end_cycles = np.asarray(end_cycles, dtype=np.int64).reshape(-1)
    if len(unit_ids) == 0 or len(unit_ids) != len(end_cycles):
        raise ValueError("unit_ids and end_cycles must be non-empty arrays of equal length.")
    fractions = tuple(float(x) for x in cutoff_fractions)
    if not fractions or any(not 0 < x < 1 for x in fractions):
        raise ValueError("All cutoff fractions must be strictly between 0 and 1.")
    selected, targets, selected_units, selected_cycles = [], [], [], []
    for uid in sorted(np.unique(unit_ids)):
        idxs = np.flatnonzero(unit_ids == uid)
        cycles = end_cycles[idxs]
        order = np.argsort(cycles)
        idxs, cycles = idxs[order], cycles[order]
        max_cycle = int(cycles[-1])
        if len(cycles) < 2 or max_cycle <= int(cycles[0]):
            raise ValueError(f"Engine {uid} does not have enough distinct cycle windows.")
        used_cycles = set()
        for frac in fractions:
            requested_cycle = int(np.floor(max_cycle * frac))
            eligible = np.flatnonzero((cycles <= requested_cycle) & (cycles < max_cycle))
            if len(eligible) == 0:
                eligible = np.flatnonzero(cycles < max_cycle)
            local_pos = int(eligible[-1])
            actual_cycle = int(cycles[local_pos])
            if actual_cycle in used_cycles:
                continue
            used_cycles.add(actual_cycle)
            selected.append(int(idxs[local_pos]))
            targets.append(float(max_cycle - actual_cycle))
            selected_units.append(int(uid))
            selected_cycles.append(actual_cycle)
    if not selected:
        raise ValueError("No pseudo-terminal validation points selected.")
    return {
        "indices": np.asarray(selected, dtype=np.int64),
        "targets": np.asarray(targets, dtype=np.float32),
        "unit_ids": np.asarray(selected_units, dtype=np.int64),
        "end_cycles": np.asarray(selected_cycles, dtype=np.int64),
        "cutoff_fractions": list(fractions),
    }
