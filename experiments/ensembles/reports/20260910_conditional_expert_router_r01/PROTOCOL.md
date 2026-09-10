# Fixed conditional expert router protocol

{
  "primary": "context hard selection minus exact Stack7, separately seeds42/43, pooled3outer8964. All other predeclared arms diagnostic; no held choice.",
  "features": "77 target-major source logits clip1e-5 +87 raw geometry nonfinite fixedzero +2304 original frozen sixview meanfloat32; total2468. Dev-only mediancenter/std, constantstd<1e-6->1, clip10.",
  "architecture": "Same linear2468->7 and zero initialization allarms; global zeros allinputs, score_only zeros77:, contextfull. No hidden layers, entropy, class weights or scheduling. Seeds change only mini-batch order.",
  "loss": "Expected seven expert BCE, quality labels own-dev only, original expertprob detached and clipped1e-5 only forloss. Raw selectedprob unchanged.",
  "training": "40 fixed epochs AdamW lr.003 wd.05 B256 clip5; shared orders byouter/seed acrossarms; finalcheckpoint only.",
  "calibration": "All18gates/raw/checkpointreplays before cal-fitting; eachhard/soft score and analyticalfixedexpert has own directqualityF1threshold on owncal; allbinariesbefore heldmetric. No additional quality reconciliation.",
  "reference": "FrozenStack7 baseline14.252818, exacttenfinaldefectbits; globalanalyticreference argmin mean_devexpertBCE plus trainedglobal control.",
  "limitations": [
    "Repeated development data; no independent new test.",
    "InnerOOF and dev-refit producers differ in training size.",
    "Original638/801oracle uses different calibrated binary actions and is not an attainable-bound for this router.",
    "No Stack7 training action: its own meta predictions on dev would be in-sample.",
    "Known raw87 storage-sensitive features are retained as available context; invariance is not claimed."
  ]
}

Registered before any fitting. Implementation source/config hashes will be bound after source review and label-free preflight.
