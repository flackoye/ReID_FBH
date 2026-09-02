# T008 D001 dev diagnostic

- Run status: `diagnostic_complete`
- Source commit: `64b7a797f9730ddd74533589a492236513cea618`
- Dirty worktree: `false`
- Queries/gallery: `738/679`
- Clean query-weighted Rank-1/mAP: `0.960705` / `0.966713`
- Pre-registered dev decision: `supports_H1`

| Condition | ΔRank-1 | ΔmAP | 95% paired-bootstrap CI for ΔmAP |
|---|---:|---:|---:|
| upper_s15 | 0.065041 | 0.050599 | [0.039036, 0.062840] |
| random_s15 | 0.035230 | 0.029191 | [0.019730, 0.039313] |
| lower_s15 | 0.023035 | 0.019968 | [0.011831, 0.028760] |
| upper_s30 | 0.165312 | 0.128683 | [0.109350, 0.148025] |
| random_s30 | 0.115176 | 0.088826 | [0.072366, 0.105302] |
| lower_s30 | 0.074526 | 0.053896 | [0.041139, 0.067201] |
| upper_s45 | 0.386179 | 0.315564 | [0.289667, 0.342151] |
| random_s45 | 0.281843 | 0.225136 | [0.201231, 0.249767] |
| lower_s45 | 0.173442 | 0.130741 | [0.110764, 0.150956] |

## Upper-minus-lower primary contrast

| Strength | Gap | 95% CI | Positive pairs |
|---|---:|---:|---:|
| s15 | 0.030631 | [0.017551, 0.043496] | 4/6 |
| s30 | 0.074787 | [0.054793, 0.094640] | 4/6 |
| s45 | 0.184823 | [0.154498, 0.215901] | 5/6 |

## Evidence boundary

This is a dev diagnostic with artificial horizontal query occlusion and one E001 checkpoint. It does not establish rider/vehicle semantics, natural-occlusion validity, method effectiveness, or novelty.
