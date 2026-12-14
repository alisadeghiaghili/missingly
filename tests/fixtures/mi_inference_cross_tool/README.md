# MI inference cross-tool evidence fixture (issue #79)

This directory scaffolds the **cross-tool conformance evidence** required by
issue #79: "at least two independent cross-tool fixtures per advertised
inference family." It is the inference-breadth counterpart of the
`../mice_numeric_fcs` fixture, which compares pooled column *means*; here the
compared quantities are pooled *inference* outputs (estimates, standard
errors, degrees of freedom, p-values).

## Status: cross-tool parity is PENDING

**No reference tool is available in the local environment** (R is not
installed), so the reference side of every comparison below is **PENDING**.
Until a CI job installs a pinned reference tool (R `mice` / `mitml`) and
generates the reference artifacts, **no parity, equivalence, or superiority
claim is made** by Missingly or by this fixture. The local tests exercise the
validator's accept/reject logic with synthetic artifacts only.

## Advertised inference families

The families for which Missingly advertises defensible coefficient+covariance
pooling (see `missingly._mi_inference.FAMILY_POOLING_VALIDITY`) are **linear**
and **glm**. Each family requires **two independent fixture datasets** with
reference-tool inference outputs; the contract format below records one
comparison per file, so CI runs two comparisons per family. (Ordinal,
multinomial, mixed, GEE, and survival families are documented as *excluded*
from coefficient pooling and therefore have no cross-tool pooling fixture.)

## Layout

| File | Role |
|---|---|
| `mi_inference_fixture.csv` | Synthetic numeric fixture (deterministic seed). |
| `mi_inference_contract.json` | Reviewed identity fields + provisional tolerances. |
| `generate_missingly_inference_reference.py` | Emits the Missingly subject artifact. |
| `validate_mi_inference_cross_tool.py` | Compares subject vs reference under the contract. |

`../test_mi_inference_cross_tool_validator.py` tests the validator's
accept/reject behaviour with synthetic artifacts (no reference tool required).

## Workflow (executed in CI, where a reference tool is available)

1. Generate the Missingly subject artifact:
   `python generate_missingly_inference_reference.py mi_inference_fixture.csv subject.json`.
2. Generate the reference artifact with the pinned reference tool (R script,
   recorded version, dataset digest) — **PENDING**.
3. Validate:
   `python validate_mi_inference_cross_tool.py reference.json subject.json mi_inference_contract.json`.

The validator recomputes the fixture CSV digest itself and requires the subject
artifact to come from the running `missingly` version, mirroring the
`mice_numeric_fcs` workflow.

## Tolerances

The tolerances in `mi_inference_contract.json` are **provisional placeholders**.
Once the reference artifacts exist, the reference version and the per-metric
tolerances must be reviewed and pinned before any conformance claim; until then
the comparison is scaffolding, not evidence of parity.