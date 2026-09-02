# T008 controlled occlusion diagnostic conclusion

## Experiment identity

- Baseline: frozen T007 E001 DeiT-Small global checkpoint, epoch 80.
- Protocol: MoRe A-to-B retrieval within each camera pair.
- Perturbation: query-only full-width horizontal bands; clean gallery extracted once.
- Conditions: upper/lower/random at 15%, 30%, and 45% image height.
- Dev run: D001, commit `64b7a797f9730ddd74533589a492236513cea618`.
- Official run: D002, commit `604d49d2b255715ef440a2ad2ebbb873c41d5ede`.
- No model parameters were updated in D001 or D002.

## Aggregate results

All values below are absolute query-weighted drops from the matching clean evaluation.

| Split | Condition | Delta Rank-1 (15/30/45%) | Delta mAP (15/30/45%) |
|---|---|---:|---:|
| dev | upper | 0.065041 / 0.165312 / 0.386179 | 0.050599 / 0.128683 / 0.315564 |
| dev | random | 0.035230 / 0.115176 / 0.281843 | 0.029191 / 0.088826 / 0.225136 |
| dev | lower | 0.023035 / 0.074526 / 0.173442 | 0.019968 / 0.053896 / 0.130741 |
| official | upper | 0.081443 / 0.239136 / 0.522547 | 0.064796 / 0.208063 / 0.453188 |
| official | random | 0.061492 / 0.173271 / 0.382345 | 0.050553 / 0.147195 / 0.326646 |
| official | lower | 0.031429 / 0.113966 / 0.252255 | 0.026496 / 0.093729 / 0.207384 |

Both splits show the same aggregate ordering at every strength:

`upper degradation > random degradation > lower degradation`.

All three positions also show monotonic degradation as the occluded height increases.

## Pre-registered upper-minus-lower contrast

The gap is `delta mAP upper - delta mAP lower`; positive values mean upper occlusion is more damaging.

| Split | Strength | Gap | 95% paired-bootstrap CI | Pairs with positive gap |
|---|---:|---:|---:|---:|
| dev | 15% | 0.030631 | [0.017551, 0.043496] | 4/6 |
| dev | 30% | 0.074787 | [0.054793, 0.094640] | 4/6 |
| dev | 45% | 0.184823 | [0.154498, 0.215901] | 5/6 |
| official | 15% | 0.038300 | [0.030412, 0.046114] | 5/6 |
| official | 30% | 0.114334 | [0.101740, 0.126793] | 5/6 |
| official | 45% | 0.245804 | [0.229673, 0.261498] | 6/6 |

Official pair02 is the only directional exception at 15% and 30%; its gap becomes positive at 45%. The other five official pairs are positive at all three strengths.

## Clean execution note

The T007 E001 official baseline was originally measured on an RTX 4090D at Rank-1 `0.8699098114` and mAP `0.8909939772`. Before any D002 occlusion condition ran, the RTX 3050 clean gate produced the same Rank-1 and mAP `0.8910308833`. The original T007 evaluator independently reproduced that RTX 3050 value exactly. Both values are retained; D002 was re-frozen against the independently reproduced local clean value without changing any occlusion condition or hypothesis rule.

## Research decision

T008 supports the pre-registered H1: the frozen global baseline has a stable, strength-dependent spatial sensitivity difference, and upper horizontal-band occlusion is more damaging than matched-area lower occlusion on both dev and official identities.

This closes the G2 phenomenon gate at the C1 evidence level. It does not establish that the upper band is a stable rider component, that the effect represents natural occlusion, that a reliability method will work, or that the candidate method is novel. Those questions remain for T009 and later C2/C3 experiments.
