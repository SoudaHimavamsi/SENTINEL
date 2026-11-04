import numpy as np
from cmapss_rul.validation_protocol import multi_cutoff_validation_indices

def test_multiple_cutoffs_use_actual_cycles_and_uncapped_targets():
    units = np.array([1,1,1,1,1,2,2,2,2])
    cycles = np.array([10,20,30,40,50,10,20,30,40])
    result = multi_cutoff_validation_indices(units, cycles, (0.5,0.7,0.9))
    assert len(result["indices"]) >= 4
    assert set(result["unit_ids"]) == {1,2}
    for uid, cyc, target in zip(result["unit_ids"], result["end_cycles"], result["targets"]):
        max_cycle = cycles[units == uid].max()
        assert target == max_cycle - cyc
        assert target > 0
    result2 = multi_cutoff_validation_indices(units, cycles, (0.5,0.7,0.9))
    assert result["indices"].tolist() == result2["indices"].tolist()
    assert result["targets"].tolist() == result2["targets"].tolist()
