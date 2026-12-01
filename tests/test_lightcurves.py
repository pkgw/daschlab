from astropy import units as u
from astropy.time import Time
from astropy.utils.masked import Masked
import numpy as np

from daschlab.lightcurves import Lightcurve, merge


def test_merge_keeps_original_row_for_nondetection():
    first = Lightcurve(time=Time([2410000, 2410001], format="jd"), masked=True)
    first["exp_local_id"] = [10, 11]
    first["reject"] = [0, 0]
    first["magcal_magdep"] = Masked([12.0, 0.0] * u.mag, mask=[False, True])
    first["magcal_local_rms"] = Masked([0.1, 0.0] * u.mag, mask=[False, True])
    first["limiting_mag_local"] = [15.0, 16.0] * u.mag
    second = first[1:]
    second["limiting_mag_local"] = [17.0] * u.mag

    merged = merge([first, second])

    np.testing.assert_array_equal(merged.time.jd, first.time.jd)
    np.testing.assert_array_equal(merged["exp_local_id"], [10, 11])
    np.testing.assert_array_equal(merged["source_lc_index"], [0, 0])
    np.testing.assert_array_equal(merged["source_lc_row"], [0, 1])
    np.testing.assert_array_equal(merged["merge_n_hits"], [1, 0])
    assert merged["magcal_magdep"][1].mask
    assert merged["limiting_mag_local"][1] == 16 * u.mag
