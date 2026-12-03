# RS2 verification: rift vs RS2 SSR

3 of 6 comparisons within 2 %. Cases marked provisional use E = 1e5 kPa, nu = 0.3, psi = 0 and the Slide2 boundary until the RS2 model files are read; the ii56 cases are fully specified in the manual.

| case | manual | RS2 SSR | rift (finest) | diff | rift per mesh (coarse→fine) | other references | verdict |
|---|---|---|---|---|---|---|---|
| vp001 | I-1 | 0.99 | 0.963 | -2.7 % | 0.995, 0.979, 0.963 | bishop 0.987, spencer 0.986, gle 0.986, janbu_corrected 0.99 (provisional) | FAIL |
| vp001 | IV-1 | 0.98 | 0.963 | -1.7 % | 0.995, 0.979, 0.963 | bishop 0.987, spencer 0.986, gle 0.986, janbu_corrected 0.99 (provisional) | pass |
| vp014 | I-10 | 1.40 | 1.403 | +0.2 % | 1.440, 1.425, 1.403 | bishop 1.409, spencer 1.406, gle 1.404 (provisional) | pass |
| vp014 | IV-14 | 1.39 | 1.403 | +1.0 % | 1.440, 1.425, 1.403 | bishop 1.409, spencer 1.406, gle 1.404 (provisional) | pass |
| vp017 | | | not run | | | | |
| vp018 | I-14 | 0.98 | 1.156 | +17.9 % | 1.264, 1.216, 1.156 | spencer_noncircular 1.01 (provisional) | FAIL |
| vp036 | I-27 | 1.31 | 1.351 | +3.1 % | 1.438, 1.364, 1.351 | bishop 1.339 (provisional) | FAIL |
| ii56-1 | | | not run | | | | |
| ii56-2 | | | not run | | | | |
| ii56-3 | | | not run | | | | |
| ii56-4 | | | not run | | | | |
| ii56-5 | | | not run | | | | |
