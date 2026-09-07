# Transfer audit: Takymu E-CUP and Kandinsky 3D article

Observed 2026-09-06. Target remains one standalone classifier above 19/20.
Source repository was inspected at commit
`abfd9c05490e41b5693991acae5373b92e893d71`.

## Takymu/ecup-task-3

The source task is 30-day GMV regression with RMSLE, not mesh multilabel F1.
Its winning second layer relies on prediction blending and public-leaderboard
quadratic probes. Those parts do not transfer to the present standalone-model
goal: F1 is not quadratic in prediction corrections, and using leaderboard
scores as equations would be both metric-incompatible and another ensemble.

| Source method | Present status | Decision |
|---|---|---|
| Random history-length masking | Closest exact test is train-time random 4/6-view subsets: both SigLIP seeds lost; DINO direction was mixed. Horizontal normal reflection and deterministic shading were also screened separately. | Do not repeat view dropping. A genuinely different raw-mesh random-camera render augmentation is being checked for feasibility. |
| Auxiliary count/horizon heads | Auxiliary defect-count head was tested with an exact allocated zero-loss control. Expanded deltas were +0.360595 and -0.034229, so the direction failed seed consistency. | Do not promote the old count recipe. Per-view MIL deep supervision is still structurally different and is being checked for novelty. |
| A second short-range recurrent branch | Analogues using global plus local crops, dense spatial tokens, ordered/cross-view Transformer pooling and label-query attention were already screened; none produced stable gains. | Closed for the tested image-head forms. |
| Platform context and cross-sectional ranks | Static mesh objects have no shared time-varying platform state. Geometry/render statistics and their train-only scaling are already inputs. | No direct transfer. |
| Bags over many seeds | Prediction averaging violates the current individual-model focus. EMA checkpoints at decay .95/.99 were already screened and did not improve robustly. | Keep two seeds for evidence; do not call a bag a standalone model. |
| Two independent validation panels and shrinkage | Current gates already use fixed train1553/calibration500/screen1021, paired bootstrap, two seeds, and require another-fold replication before promotion. | Retain as experiment-selection discipline because local-to-LB optimism is known. |
| Residual orthogonalization before trying another model | Useful as a novelty diagnostic, but the source applies it to ensemble correction vectors. | May rank future representation candidates; cannot itself raise a standalone model score. |

## Kandinsky 3D article

The article describes a generative geometry-and-texture system, while this task
classifies existing meshes. DiT and Flow Matching denoisers therefore are not
direct classifier recipes. The potentially useful component is a pretrained 3D
encoder latent, not the generative sampling path.

| Article method | Present status | Decision |
|---|---|---|
| DINOv2 image conditioning | DINOv2 B/L/G frozen descriptors, DINO fine-tuning, masked normal-domain adaptation and joint SigLIP+DINO heads were tested. Best DINO branches remained below SigLIP; masked adaptation lost about 1.47 points. | Already tested in relevant classifier forms. |
| Multi-view rendering and cross-view consistency | Every leading image model uses all six organizer normal-map views. Class-specific view attention, query cross-attention, cross-view Transformer, ordered views, covariance, view relations and random view subsets were tested. | Broadly tested; raw-mesh random camera generation remains distinct. |
| Separate geometry and visual paths | Current standalone heads fuse image descriptors with statistical geometry; separate quality/defect heads, visual-to-geometry gating, topology and dense spatial branches were also screened. | Already tested in multiple controlled forms. |
| Point/unstructured/hierarchical 3D encoders | DGCNN full transfer failed badly; frozen OpenShape failed, while a full OpenShape adaptation is now running. PointNeXt has a hash-locked Colab package but awaits native-reference validation. Uni3D was blocked by checkpoint-license evidence. | Active, not a missing category. |
| Geometry VAE / structured latent encoder | 2D masked-normal reconstruction was negative, but it is not a pretrained 3D VAE latent. No TRELLIS/3DShape2VecSet encoder result exists in the registry. | One official encoder candidate is under license/checkpoint/T4 feasibility review. |
| Gaussian 3D representation | No direct Gaussian-splat encoder has been evaluated. Organizer inputs are meshes without textures/cameras; conversion may discard topology and add a costly preprocessing domain shift. | Lower priority than pretrained mesh/point latent encoders. |
| DiT / Flow Matching | These generate latents from noise and do not supply a direct discriminative feature advantage once a pretrained encoder is available. | Do not train a diffusion model for this classifier. |

## Actions opened from the audit

1. CPU feasibility of deterministic random-camera normal-map rendering from the
   raw NPZ meshes, compared with organizer foreground and normal conventions.
2. A fixed auxiliary per-view MIL supervision gate on the existing frozen
   SigLIP descriptors, only if repository-wide novelty review passes.
3. Metadata-only review of one pretrained 3D VAE/structured-latent encoder with
   explicit checkpoint license and a realistic T4 encoder-only path.

No leaderboard probing, prediction blend, diffusion training, GPU interruption
or label change is authorized by this audit.
