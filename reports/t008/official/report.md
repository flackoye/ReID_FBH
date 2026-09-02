# T008 D002 official diagnostic

- Run status: `diagnostic_complete`
- Source commit: `604d49d2b255715ef440a2ad2ebbb873c41d5ede`
- Dirty worktree: `false`
- Queries/gallery: `3659/3450`
- Clean query-weighted Rank-1/mAP: `0.869910` / `0.891031`
- Pre-registered dev decision: `supports_H1`

| Condition | ΔRank-1 | ΔmAP | 95% paired-bootstrap CI for ΔmAP |
|---|---:|---:|---:|
| upper_s15 | 0.081443 | 0.064796 | [0.057768, 0.071953] |
| random_s15 | 0.061492 | 0.050553 | [0.044616, 0.056606] |
| lower_s15 | 0.031429 | 0.026496 | [0.021707, 0.031382] |
| upper_s30 | 0.239136 | 0.208063 | [0.196963, 0.218806] |
| random_s30 | 0.173271 | 0.147195 | [0.137783, 0.156694] |
| lower_s30 | 0.113966 | 0.093729 | [0.085709, 0.101882] |
| upper_s45 | 0.522547 | 0.453188 | [0.440141, 0.465644] |
| random_s45 | 0.382345 | 0.326646 | [0.314152, 0.339167] |
| lower_s45 | 0.252255 | 0.207384 | [0.196421, 0.218409] |

## Upper-minus-lower primary contrast

| Strength | Gap | 95% CI | Positive pairs |
|---|---:|---:|---:|
| s15 | 0.038300 | [0.030412, 0.046114] | 5/6 |
| s30 | 0.114334 | [0.101740, 0.126793] | 5/6 |
| s45 | 0.245804 | [0.229673, 0.261498] | 6/6 |

## Evidence boundary

This is a dev diagnostic with artificial horizontal query occlusion and one E001 checkpoint. It does not establish rider/vehicle semantics, natural-occlusion validity, method effectiveness, or novelty.
