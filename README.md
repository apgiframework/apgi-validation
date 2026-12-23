# APGI Validation Framework

Registered protocols, scientific conformance tests and an independent validation and falsification pipeline for the APGI (Allostatic Precision-Gated Ignition) theory, measured against the APGI Single Source of Truth (SSOT), framework v1.2.

[![Test Suite](https://github.com/apgiframework/apgi-validation/actions/workflows/tests.yml/badge.svg)](https://github.com/apgiframework/apgi-validation/actions/workflows/tests.yml)
[![Validation gates](https://github.com/apgiframework/apgi-validation/actions/workflows/validation-gates.yml/badge.svg)](https://github.com/apgiframework/apgi-validation/actions/workflows/validation-gates.yml)
[![Security Audit](https://github.com/apgiframework/apgi-validation/actions/workflows/security.yml/badge.svg)](https://github.com/apgiframework/apgi-validation/actions/workflows/security.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-5b6b7f)](pyproject.toml)
[![Protocols](https://img.shields.io/badge/protocols-1.2.0-5b6b7f)](protocols/CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/code-MIT-2a5db0)](LICENSE)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.21632263-2a5db0)](https://doi.org/10.5281/zenodo.21632263)

[Paper](https://doi.org/10.5281/zenodo.21632263) · [Protocols](protocols/) · [Quickstart](#quickstart) · [Documentation](docs/) · [Release status](RELEASE_CHECKLIST.md) · [Reproducibility package](release/README.md) · [Archive](https://doi.org/10.5281/zenodo.21632263)

> A passing validator, test or simulation is evidence about the code, never evidence that APGI describes the brain. The bundled data are synthetic: they cannot confirm or falsify any registered prediction (S4-VAL-11.5).

## What this repository does

A computational framework for validating and falsifying Active Inference and Predictive Processing models through systematic experimentation.

This repository contains all code needed to reproduce the validation protocols, falsification tests, and computational benchmarks presented in our work on the Allostatic Precision-Gated Ignition (APGI) theory framework. It combines theoretical formalization, computational benchmarking, and empirical validation through a unified CLI interface with comprehensive testing and security features:

- **the registered protocols:** the eight experimental protocols (Protocol 0–7) at specification release 1.2.0, with schema, cross-field and checksum validation;
- **the canonical core:** `apgi_core/`, whose every drive path runs through the SSOT v1.2 reference step and is tested against golden vectors pinned from apgi-lean;
- **the validation and falsification protocols:** `Validation/` and `Falsification/`, with framework-level aggregators and a K-gate validation pipeline;
- **the theory modules, GUIs and CLI:** `Theory/`, seven desktop GUIs and `main.py`.

Every registered prediction ends as CONFIRMED, FALSIFIED or INDETERMINATE. A failure to confirm is never reported as falsification.

## Status and scope

State as of 2026-12-23, for APGI v1.2.

- **Versions.** Application 1.3.0 · protocol bundle 1.2.0 · K-gate catalog 0.1.0 · report schema 2.0.0. The application version is independent of the APGI framework release (v1.2) and of the protocol bundle.
- **The canonical core conforms to SSOT v1.2.** Every library drive path computes EQ-DRIVE-1 (SSOT §7.5); θ_floor = 0 holds in every canonical path (§8.2, §10.1); the OP-V12 design point is declared (γ_sig = 7.5, θ₀ = 0.62 AU, r_max = 10 s⁻¹, giving a soft floor of 0.0095 and a stimulus-free rate of 0.095 s⁻¹). The uncentered v1.1 form survives only as `uncentered_signal_v11`.
- **Golden vectors are pinned.** `.apgi-spec.lock` pins 57 vectors in 14 families from apgi-lean commit `dd662cc5d7cbdb91909a54c8346617c157b3a978`.
- **No K-gate has been evaluated.** No frozen, consented empirical dataset exists yet (prerequisites S4-REC-01, S4-REC-02), so every gate in `release/results/tables/k-gate-status.csv` is `NOT_EVALUATED`.
- **Every protocol is `pre_collection`.**
- **Open external gates:** B-11 (release tag `v1.2.0`), B-14 (recording the verified OSF Amendment 2 filing and its digest) and B-16 (corpus re-pin at release). B-07 and B-17 were waived by the author for v1.2 on 2026-12-09 and were not performed.
- **Full release status:** [`RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md). Tag only a commit whose CI is green on Python 3.11 and 3.12.

## Quickstart

### Installation

First, clone this repository to your local machine:

```bash
git clone https://github.com/apgiframework/apgi-validation.git
cd apgi-validation
```

We recommend creating a virtual environment for this project:

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install the required Python packages. `requirements.txt` includes `requirements-protocols.txt`, so this single command installs everything:

```bash
python3 -m pip install -r requirements.txt
```

To install only the core CLI and GUIs, without the heavier protocol stack (torch, PyMC, MNE):

```bash
python3 -m pip install .
```

Or as an editable install with the protocol extras and dev tooling:

```bash
python3 -m pip install -e '.[protocols,dev]'
```

The installed package also provides the `apgi-cli` command, equivalent to `python3 main.py`.

### Required Environment Variables

Copy the template and generate a master key:

```bash
cp .env.example .env
```

```bash
python3 -c "from cryptography.fernet import Fernet; print('APGI_MASTER_KEY=' + Fernet.generate_key().decode())" >> .env
```

`APGI_MASTER_KEY` is the only key you must supply. It encrypts the pickle, backup-HMAC and JWT keys, each of which is minted automatically into `.keys/` on first run. Keep it safe: if it is lost, existing key files cannot be decrypted, and the framework will refuse to start rather than silently replacing them. Recover by restoring the key, or by rotating, which mints new keys and invalidates artefacts signed under the old ones:

```bash
python3 -c "from utils.key_rotation_manager import get_key_rotation_manager; print(get_key_rotation_manager().force_rotation())"
```

For development and CI you can skip the master key entirely by allowing an ephemeral one — never do this in production (it is refused when `APGI_ENV=production`):

```bash
export APGI_ALLOW_EPHEMERAL_MASTER_KEY=1
```

Authentication is enforced by default. GUIs require `--token`; for local single-user work, set `APGI_ENFORCE_AUTH=0` to get an auto-generated 24-hour development token.

### Quick Start

Run the CLI to see available commands:

```bash
python3 main.py --help
```

Run a formal model simulation (the SSOT v1.2 minimal core at the OP-V12 design point) with default parameters:

```bash
python3 main.py formal-model --plot
```

Run with custom parameters. Output files must be `.csv` or `.json` and live under `results/`:

```bash
python3 main.py formal-model --simulation-steps 500 --dt 0.01 --output-file results/results.csv
```

Validate the registered protocols:

```bash
make protocols-check   # python3 scripts/validate_protocols.py
```

## Data Availability

No empirical (human) dataset is shipped in this repository. The bundled EEG, fMRI vmPFC and cross-cultural files are **synthetic** and support method validation only; they cannot confirm or falsify any registered prediction (S4-VAL-11.5). Data are organized in `data_repository/`:

- `synthetic_data/` - Simulated (synthetic) datasets and their metadata, used for method validation only; not empirical evidence
- `raw_data/` - Demonstration input files and their metadata
- `processed/` - Processed outputs and processing summaries
- `dashboard_data/` - Pre-computed results for dashboard visualization

Dataset documentation, codebooks and data specifications are in `release/data-dictionary.json` and `docs/`.

Validation results and performance profiles are written to `apgi_outputs/` (created on first run; see `utils/output_paths.py`) for rapid reproduction of figures and statistical analyses.

## Theory Modules

The theoretical foundation of APGI is implemented in the `Theory/` directory. **`APGI_Canonical_V12.py`** is the canonical SSOT v1.2 minimal-core model-prediction runner; the other theory scripts are named experimental variants, and their outputs must not be presented as predictions of the minimal core.

### Core Components

- **`APGI_Canonical_V12.py`** - SSOT v1.2 minimal core, the canonical model-prediction runner
- **`APGI_Bayesian_Estimation_Framework.py`** - Bayesian parameter estimation with precision-weighted prediction errors
- **`APGI_Computational_Benchmarking.py`** - Performance profiling and scaling analysis
- **`APGI_Cross_Species_Scaling.py`** - Cross-species neural dynamics comparison
- **`APGI_Cultural_Neuroscience.py`** - Cultural variation in predictive processing
- **`APGI_Entropy_Implementation.py`** - Information-theoretic entropy measures for APGI signals
- **`APGI_Falsification_Framework.py`** - Falsification protocol infrastructure
- **`APGI_Fractal_Threshold_Dynamics.py`** - Fractal and DFA-based threshold dynamics analysis
- **`APGI_Hierarchical_Temporal_Tiling.py`** - Hierarchical temporal tiling for multi-scale integration
- **`APGI_Information_Theoretic_Bandwidth.py`** - Information-theoretic bandwidth and capacity analysis
- **`APGI_LNN_Bifurcation_Analysis.py`** - Liquid neural network bifurcation analysis
- **`APGI_Liquid_Network_Implementation.py`** - Liquid-state network dynamics implementation
- **`APGI_Multimodal_Classifier.py`** - Multimodal signal classification
- **`APGI_Multimodal_Integration.py`** - Cross-modal integration protocols
- **`APGI_Neuromodulatory_Control_System.py`** - Neuromodulatory gain-control mechanisms
- **`APGI_Open_Science_Framework.py`** - Open science reproducibility utilities
- **`APGI_Parameter_Estimation.py`** - Maximum likelihood and Bayesian parameter estimation
- **`APGI_Psychological_States.py`** - Psychological state inference from APGI signals
- **`APGI_Somatic_Marker_Identifiability.py`** - Somatic marker identifiability analysis
- **`APGI_Thermodynamic_Program_Aggregator.py`** - Thermodynamic program aggregation utilities
- **`APGI_Turing_Machine.py`** - Turing-complete APGI computation model

All theory modules can be run independently or through the unified CLI in `main.py`.

## Protocol Specification (v1.2.0)

`protocols/` holds the eight registered experimental protocols (Protocol 0–7) at specification release **1.2.0**, adapted from the owner-supplied v1.2 protocol copies. `protocols/CHANGELOG.md` lists every change from 1.0, the runtime scope and provenance, and the source-lock requirements that remain open; `protocols/AMENDMENT-2-TRACE.json` records the Amendment 2 edit trace; `protocols/MANIFEST.json` pins each file's SHA-256.

| ID | File | Registered predictions |
|----|------|------------------------|
| APGI-P00 | `protocol_0_hep_proxy_validation.json` | Pred 0.A–0.C |
| APGI-P01 | `protocol_1_cardiac_eeg.json` | Pred 1.A–1.F |
| APGI-P02 | `protocol_2_somatic_agent_sim.json` | Pred 2.A–2.G |
| APGI-P03 | `protocol_3_anticipation_fmri.json` | Pred 3.A–3.D |
| APGI-P04 | `protocol_4_metabolic_crossover.json` | Pred 4.A–4.C |
| APGI-P05 | `protocol_5_causal_tms.json` | Pred 5.A–5.E |
| APGI-P06 | `protocol_6_ignition_ieeg.json` | Pred 6.A–6.E |
| APGI-P07 | `protocol_7_doc_biomarker.json` | Pred 7.A–7.G (7.G primary) |

Validate the release (schema, cross-field arithmetic, exact Protocol 0–7 membership and manifest checksums); CI runs the same check:

```bash
make protocols-check   # python3 scripts/validate_protocols.py
```

Rules the validation code follows under 1.2.0:

- **Three-way verdicts.** Each registered prediction is CONFIRMED, FALSIFIED or INDETERMINATE (`utils.protocol_loader.classify_prediction`). A failure to confirm is not falsification. The simulations here never apply a registered falsifying rule to empirical data, so they report a registered prediction as confirmed (synthetic) or INDETERMINATE, never as falsified.
- **κ is uncalibrated.** `apgi_parameters.kappa.value` is `null`; it is the ATP/bit energy–information bridge, never the ignition steepness (`gamma_sig`).
- **No legacy defaults.** `KAPPA = 100`, `ALPHA = 0.3` and `BETA = 0.7` are not registered values; read thresholds and cohort sizes from the protocol JSON.
- **Status, not validation.** Every protocol is `pre_collection`; passing the validator checks structure, not scientific validity or regulatory approval.

The pre-1.1 typed-benchmark template now lives at `config/apgi_protocol_template.json` for reference only.

## Validation Protocols

Systematic validation protocols are implemented in the `Validation/` directory:

### Protocol 1: Synthetic EEG Classification

**File:** `VP_01_SyntheticEEGMLClassification.py`

Validates APGI predictions using machine learning classification of synthetic EEG signals. Generates synthetic P3b waveforms with varying latency and amplitude, then tests classification accuracy.

Run:

```bash
python3 Validation/VP_01_SyntheticEEGMLClassification.py
```

### Protocol 2: Behavioral Bayesian Comparison

**File:** `VP_02_BehavioralBayesianComparison.py`

Compares APGI model predictions against behavioral data using Bayesian model comparison metrics.

### Protocol 3: Active Inference Agent Simulations

**File:** `VP_03_ActiveInferenceAgentSimulations.py`

Runs agent-based simulations to validate active inference predictions in controlled environments. The extended protocol is described in `docs/ActiveInference-AgentSimulations-Protocol3.md`.

### Additional Protocols

- **`VP_00_HEPProxyValidation.py`** - HEP proxy validation (EP-0)
- **`VP_04_PhaseTransitionEpistemicLevel2.py`** - Information-theoretic phase transition analysis (Level 2)
- **`VP_05_EvolutionaryEmergence.py`** - Evolutionary plausibility and mathematical validation supplement
- **`VP_06_LiquidNetworkInductiveBias.py`** - Computational architecture energy comparison
- **`VP_07_TMSCausalInterventions.py`** - TMS and pharmacological intervention validation
- **`VP_07a_MathematicalConsistency.py`** - Mathematical consistency (SymPy symbolic verification)
- **`VP_08_PsychophysicalThresholdEstimation.py`** - Psychophysical threshold estimation and individual differences
- **`VP_09_NeuralSignaturesEmpiricalPriority1.py`** - Convergent neural signatures
- **`VP_10_CausalManipulationsPriority2.py`** - Causal manipulations
- **`VP_11_MCMCCulturalNeurosciencePriority3.py`** - MCMC cultural neuroscience
- **`VP_12_ClinicalCrossSpeciesConvergence.py`** - Clinical and cross-species convergence
- **`VP_13_EpistemicArchitecture.py`** - Epistemic architecture predictions
- **`VP_14_FMRIAnticipationExperience.py`** - fMRI anticipation and experience validation
- **`VP_15_FMRIAnticipationVmPFC.py`** - fMRI vmPFC anticipation paradigm (stub, synthetic)
- **`VP_16_MetabolicATPGroundTruth.py`** - Metabolic ATP ground truth
- **`VP_17_AllenVisualCodingFatigue.py`** - Allen Visual Coding fatigue analysis
- **`VP_18_EEGMicrostateGFPP3b.py`** - EEG microstate energy analysis (GFP, P3b)
- **`VP_19_InformationErasureMVPA.py`** - Information erasure: MVPA decoding of non-selected representations
- **`VP_20_EmpiricalIEEG.py`** - Intracranial EEG pipeline (BIDS-iEEG)
- **`VP_21_FreeEnergyPredictionError.py`** - Free-energy approximation via dual-channel prediction-error tracking
- **`VP_22_FMRIAnticipationExperience.py`** - fMRI anticipation versus experience (somatic marker)
- **`VP_ALL_Aggregator.py`** - Framework-level validation aggregator
- **`Master_Validation.py`** - Master validation module used by the orchestration

Run all validations:

```bash
python3 main.py validate --all-protocols
```

## Falsification Protocols

Rigorous falsification tests are implemented in the `Falsification/` directory:

### Core Falsification Tests

- **`FP_01_ActiveInference.py`** - Active inference model falsification
- **`FP_02_AgentComparisonConvergenceBenchmark.py`** - Multi-agent convergence benchmarks
- **`FP_03_FrameworkLevelMultiProtocol.py`** - Framework-level multi-protocol testing
- **`FP_04_PhaseTransitionEpistemicArchitecture.py`** - Phase transition analysis
- **`FP_05_EvolutionaryPlausibility.py`** - Evolutionary plausibility
- **`FP_06_LiquidNetworkEnergyBenchmark.py`** - Liquid network energy benchmark
- **`FP_07_MathematicalConsistency.py`** - Mathematical consistency checks
- **`FP_08_ParameterSensitivityIdentifiability.py`** - Parameter sensitivity and identifiability analysis
- **`FP_09_NeuralSignaturesP3bHEP.py`** - Neural signatures (P3b, HEP)
- **`FP_10_BayesianEstimationMCMC.py`** - Bayesian estimation with MCMC
- **`FP_11_LiquidNetworkDynamicsEchoState.py`** - Liquid network dynamics (echo state)
- **`FP_12_CrossSpeciesScaling.py`** - Cross-species scaling and clinical convergence
- **`FP_13_Clinical_CrossSpecies_Convergence.py`** - Clinical cross-species convergence
- **`FP_14_fMRI_Anticipation_vmPFC.py`** - fMRI anticipation (vmPFC-like)
- **`FP_15_AllenVisualCoding_Fatigue.py`** - Allen Visual Coding fatigue threshold dynamics
- **`FP_ALL_Aggregator.py`** - Aggregates falsification results
- **`Master_Falsification.py`** - Master falsification orchestrator

Run the falsification aggregator:

```bash
python3 Falsification/FP_ALL_Aggregator.py
```

## GUI Applications

Launch graphical interfaces for interactive exploration:

```bash
python3 Theory_GUI.py         # Theory module GUI
python3 Validation_GUI.py     # Validation protocols GUI
python3 Falsification_GUI.py  # Falsification tests GUI
python3 Protocols_GUI.py      # Protocol validation GUI
python3 OSF_GUI.py            # Open Science Framework protocol management GUI
python3 Tests_GUI.py          # Test runner GUI
python3 Utils_GUI.py          # Utilities GUI
```

Each GUI also has a `make` target, for example `make gui-validation`. See `docs/GUI-User-Guide.md`.

## Configuration

Configuration files are in the `config/` directory:

- **`default.yaml`** - Default configuration settings
- **`config_schema.json`** - Configuration validation schema
- **`profiles/`** - Clinical phenotype profiles (for example ADHD, anxiety-disorder, research-default); 23 disorder profiles plus `research-default.yaml` and `test_profile.yaml`, documented in `docs/CLINICAL-PHENOTYPE-MAPPING.md`. They are simulation configurations, not diagnostic instruments.
- **`versions/`** - Version-specific configurations

Override core parameters with a JSON object of SSOT v1.2 core parameters stored under `config/`. Changing an OP-V12 value marks the run as custom and unfitted:

```bash
echo '{"tau_S": 0.35}' > config/custom_params.json
python3 main.py formal-model --params config/custom_params.json
```

Use `python3 main.py --config-file <path> <command>` to load a different configuration file.

### APGI System API

Like every APGI application, this repository talks to the hosted API at `https://api.apgiframework.com`. Use `utils/apgi_api_client.py` rather than hardcoding a URL:

```python
from utils.apgi_api_client import get_client

client = get_client()          # reads APGI_API_URL / APGI_API_TOKEN
client.meta()                  # citation, licence and release-state identifiers
```

Set `APGI_API_URL` only for staging or a local API (plain `http` is accepted for loopback hosts only).

## Testing

Comprehensive test suite with property-based testing:

```bash
# Run all tests
python3 -m pytest

# Run specific test categories
python3 -m pytest tests/test_cli_integration.py                    # CLI integration
python3 -m pytest tests/test_utility_modules.py                    # Utility modules
python3 -m pytest tests/test_file_io_real.py                       # File I/O
python3 -m pytest tests/test_data_pipeline_end_to_end.py           # Data pipeline
python3 -m pytest tests/test_property_based.py                     # Property-based tests
python3 -m pytest tests/test_validation_falsification_protocols_individual.py  # Protocols
python3 -m pytest tests/test_performance_regression.py             # Performance
python3 -m pytest tests/test_concurrent_config_access.py           # Concurrency

# SSOT v1.2 conformance
python3 -m pytest tests/test_scientific_conformance.py tests/test_golden_vectors.py
```

Run with coverage:

```bash
python3 -m pytest --cov=utils --cov=Theory --cov=Validation --cov=Falsification
```

`RELEASE_CHECKLIST.md` maps each SSOT §24 conformance test (TC-01–TC-26) to the test that checks it, or to the repository where it is checked.

## Reproducibility

- **Environment:** Python 3.11 is the reference environment, and the `Dockerfile` pins `python:3.11-slim-bookworm` by digest; CI also tests 3.12. `requirements.lock` holds exact pins (`make lock-check` verifies it against `requirements.txt`).
- **Pinned inputs:** `protocols/MANIFEST.json` pins every protocol file by SHA-256 (`make manifest-check`); `.apgi-spec.lock` pins the golden vectors and their apgi-lean source commit.
- **Release package:** `release/` holds the protocol and analysis manifests, data dictionary, environment lock, source commits, exclusions, K1–K8 gate table and checksums. Rebuild it with `python scripts/build_release_package.py` and verify it with `python scripts/build_release_package.py --check`.
- **Approval** of the package for archival deposit requires the release certificate described in `docs/validation/release-procedure.md` (APGI-REL-005).

## Repository map

```text
apgi-validation/
├── apgi_core/                 # Canonical SSOT v1.2 core (reference_v12, ssot_core, v12, full_model)
├── Theory/                    # Theoretical framework implementations
├── Validation/                # Validation protocols
├── Falsification/             # Falsification test protocols
├── utils/                     # Utility modules
│   ├── errors.py              # Typed error taxonomy
│   ├── security_audit_logger.py  # Security auditing
│   ├── cache_manager.py       # Cache governance
│   ├── data_protection.py     # Data protection workflows
│   ├── protocol_loader.py     # Protocol loading and three-way verdicts
│   ├── apgi_api_client.py     # Client for the hosted APGI System API
│   └── ...
├── protocols/                 # Protocol specification release 1.2.0 (JSON + schema)
├── scripts/                   # validate_protocols.py, build_release_package.py, release tooling
├── config/                    # Configuration files and clinical phenotype profiles
├── data_repository/           # Data storage
│   ├── synthetic_data/
│   ├── raw_data/
│   ├── processed/
│   └── dashboard_data/
├── gui/                       # Shared GUI components and headless runner
├── release/                   # Reproducibility package (manifests, gate table, checksums)
├── tests/                     # Comprehensive test suite
├── docs/                      # Documentation
├── dev-docs/                  # GUI test checklists and coverage notes
├── infra/                     # Cloud Run deployment
├── main.py                    # Unified CLI (also installed as apgi-cli)
└── apgi_outputs/              # Output directory, created on first run
    └── performance_profiles/
```

## Security Features

- Secure module loading with path validation
- Persistent audit logging (`SecurityAuditLogger`)
- Dependency vulnerability scanning (pip-audit integration)
- Thread-safe configuration access
- Deny-by-default security context
- Automated SAST/DAST in CI pipeline (Bandit, Semgrep, Safety)
- Typed error taxonomy with domain-specific exceptions
- Data protection workflows with secure deletion
- Master-key encryption of the pickle, backup-HMAC and JWT keys, with authentication enforced by default

## Documentation

Additional documentation is available in `docs/`:

- **`APGI-Design-Guide.md`** - UI/UX design specifications
- **`APGI-Equations.md`** - Complete mathematical formalization
- **`Parameter-Specifications.md`** - Parameter specifications
- **`APGI-Empirical-Credibility-Roadmap.md`** - Empirical validation roadmap
- **`Compliance-Matrix.md`** - Regulatory compliance matrix
- **`APGI-Falsification-Criteria.md`** - Falsification criteria
- **`Installation.md`**, **`Tutorial.md`**, **`Troubleshooting.md`** - Setup, walkthrough and common problems
- **`validation/`** - Formulation register, traceability, governance and release procedure

## How this relates to the other APGI repositories

- **[apgi-framework](https://github.com/apgiframework/apgi-framework):** the companion code for the four APGI papers, including their figure and simulation scripts (tag `v1.1.0`).
- **[apgi-implementation](https://github.com/apgiframework/apgi-implementation):** the reference implementation of the v1.2 core.
- **[apgi-lean](https://github.com/apgiframework/apgi-lean):** the registry, the Lean proofs and the verification routines. This repository pins its golden vectors in `.apgi-spec.lock`, and apgi-lean cross-checks this repository's `apgi_core` package at a pinned commit. Conformance tests TC-01, 02, 03, 11, 12, 17, 22 and 23 are checked there, not here.
- **[apgi-research](https://github.com/apgiframework/apgi-research):** the desktop platform for paradigm simulations and human-supervised parameter tuning. It still ships protocol specification 1.1.0; this repository carries the 1.2.0 bundle.
- **apgi-validation (this repository):** the application layer. It holds the registered protocol bundle, the canonical core, the validation and falsification protocols, and the K-gate pipeline. Comparing analysis code with the pre-registration (TC-25, TC-26) belongs here.

Every APGI application uses the hosted APGI System API at `https://api.apgiframework.com`.

## Validation and limitations

- The bundled data are synthetic. They support method validation only and cannot confirm or falsify a registered prediction.
- No K-gate has been evaluated, because no frozen, consented empirical dataset exists yet.
- Passing the protocol validator checks structure, not scientific validity or regulatory approval.
- κ is uncalibrated and has no adopted value.
- TC-26 is only partly automated: comparison with the locked OSF record is manual. TC-08, 15, 16, 19, 20, 21 and 25 are not covered here; they need recovery runs, data or cross-repository audits.
- The declared divergence `SCI-F1-QUADRATIC-LEGACY` is a strict expected failure, so a fix fails CI until it is recorded.
- Release blockers B-07 (second reader) and B-17 (independent review) were waived by the author on 2026-12-09 and were not performed. No statement in this repository is an independent review.
- Theory scripts other than `APGI_Canonical_V12.py` are experimental variants; their outputs are not predictions of the minimal core.

## Citation

Cite the APGI release that this repository validates. Until the v1.2 record is published, use the all-versions Zenodo DOI:

```bibtex
@software{apgi_validation_framework,
  author  = {{APGI Framework}},
  title   = {{APGI} Validation Framework: Allostatic Precision-Gated Ignition ({APGI})},
  year    = {2026},
  version = {1.2.0},
  doi     = {10.5281/zenodo.21632263},
  url     = {https://github.com/apgiframework/apgi-validation}
}
```

After the release, cite the version DOI (10.5281/zenodo.25024109 once published) and the repository tag. The machine-readable metadata is in [`CITATION.cff`](CITATION.cff); these DOIs identify the APGI framework archive, not a software-specific deposit.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
