# MORE-A2B-PERPAIR-v1

This directory records a deterministic implementation of the evaluation
protocol described by the MoRe paper.

## Paper facts

- Evaluation is performed for each camera pair.
- Images from one camera are used as probe/query and images from the other as
  gallery.
- The experiment is multi-shot versus multi-shot.
- Distractors are evaluated separately as a stress test.

## Version 1 implementation choices

- `camA` is query and `camB` is gallery.
- Retrieval is restricted to the matching camera pair.
- Distractors are not included.
- Pair-level metrics are reported before choosing an aggregation rule.

The paper does not explicitly state the A/B direction or how the six pair-level
metrics are aggregated. These choices must therefore be reported as protocol
decisions rather than paper facts.

Run the manifest generator from the project root:

```powershell
python tools\build_more_protocol.py
```

The generated `query.txt` and `gallery.txt` files contain paths relative to the
`MoRe - Final Version` directory. No images are copied into this repository.
