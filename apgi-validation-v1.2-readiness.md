# APGI framework v1.2 readiness assessment

**Status: blocked; not a release certification.** This is an initial assessment of
the validation repository, not evidence that all SSOT requirements have been
checked. The framework, the application, and the registered protocol bundle have
separate versions. The application remains 1.3.0 and the locked bundle remains
1.1.0; neither is evidence of framework v1.2 conformance.

## Source and authority

The supplied [v1.2 SSOT](../sources/APGI-Single-Source-of-Truth-v1.2.md) is
preserved byte-for-byte with SHA-256
`6f95fc8e274acc0615e66ce4c7a6a93edf359cce942d7d219ae63aa1fe201de8`.
It is a working source, not an independently verified OSF registration or a
pinned apgi-lean registry. SSOT §3 gives the registered protocol and amendments
precedence for confirmatory methods and decisions. The registry, source pins,
approved 1.1-to-1.2 mapping, and authoritative registered records must be
obtained and compared before changing the locked protocol bundle or its hashes.

## Observed implementation gaps

These observations identify work, not an exhaustive audit of every implementation.
Line references may move as the code changes.

| Area | Evidence in this checkout | Work needed before claiming v1.2 |
|---|---|---|
| Bundle and registered fidelity (TC-26) | `protocols/MANIFEST.json` and all eight protocol JSON files identify 1.1.0. The existing validator explicitly validates 1.1. | Compare against the locked OSF record and amendments, establish an approved mapping and fixtures, then update versioned artifacts and integrity locks through the controlled release process. Do not infer registered changes from the SSOT. |
| Core drive and null point (TC-04, TC-07, TC-09) | `apgi_core/engine.py` uses uncentered absolute error. `apgi_core/model.py:compute_signal` uses a squared-error formulation. | Identify all production paths and implement or explicitly label their formulations; the v1.2 core uses relative precision and signed excess `abs(z) - sqrt(2/pi)` (SSOT §7.5). Compare with pinned upstream reference vectors. |
| Pipeline and estimators (TC-17, TC-18) | `APGIModel.step` in `apgi_core/model.py` updates predictions and statistics before z-scoring, and reuses the statistics for precision. | Implement the SSOT §10 order, separate estimators, and pre-update reference statistics; validate complete trajectories against independently generated vectors. |
| Ignition and threshold (TC-06, TC-11–13, TC-20) | `APGIModel.step` uses a hard decision; `APGIFullDynamicModel.step` samples its per-step propensity directly and computes ignition after accumulation and threshold update. `enforce_stability` floors theta at 0.1 and clips S to nonnegative values. | Reconcile each path with the declared configuration and SSOT §§8–10, including hazard sampling, read-out separation, exactly-once reset and retention, and the specified floor. Preserve registered alternative orders as explicitly labeled deviations where applicable. |
| Operating point (TC-14) | No demonstrated OP-V12 reporting across the simulation paths has been established by this assessment. | Declare the configuration used and report gamma times theta, the soft floor, and the stimulus-free event rate. OP-V12 is a named design point, not a replacement of the series default or a fitted value (SSOT §9.3). |
| Registries and vectors (TC-01–03, TC-18, TC-21–24) | The authoritative `apgi-lean/specification` registry, Lean build, production pins, and upstream golden vectors are not part of this checkout. | Pin the authoritative revision and its sources, verify hashes and provenance, and run the cross-repository and Lean checks. Do not substitute locally invented vectors for independent evidence. |
| Data and review (TC-08, TC-15, TC-19, TC-25–26) | Existing tests and simulated examples do not establish the required recovery, independent data, registered-fidelity or end-to-end evidence. | Link reproducible evidence for each acceptance criterion, including data permissions and independent review; mark unavailable evidence as blocked. |

The existing traceability register predates the supplied SSOT. In particular, its
SCI-001 “implemented” assertion must not be read as v1.2 conformance: the drive
specified in SSOT §7.5 differs from the implementations above. A passing legacy
test validates only the behavior it actually exercises.

## External release gates

SSOT §§30–32 list open gates including independent second reading of the OSF
hypothesis register (B-07), release tag, DOI, licenses and manifest (B-11),
prospective Amendment 2 where required (B-14), publication-corpus repinning
(B-16), and independent scientific, mathematical, implementation and statistical
review (B-17). Their status must be verified against current authoritative
records; the attachment is a snapshot, not evidence of later closure. Do not
create a tag, archive, or claim approval on the strength of this assessment.

## Next verification sequence

1. Obtain the immutable apgi-lean registry revision, reference implementations,
   vectors, registered OSF materials, and amendment evidence; verify their pins.
2. Map every executable model and protocol to its intended formulation and
   registered analysis. Record incompatible behavior and migration impact.
3. Implement and independently test the v1.2 configurations and reporting; retain
   versioned legacy behavior where required for reproducibility.
4. Run TC-01–26 with linked results, including Python 3.11 and 3.12, GUI and
   executable workflows, registered fidelity, and independent review. A missing
   test or external artifact is not a pass.
5. Complete the release certificate, gate records, manifest, tag and archive only
   after the required authorities and acceptance criteria are satisfied.
