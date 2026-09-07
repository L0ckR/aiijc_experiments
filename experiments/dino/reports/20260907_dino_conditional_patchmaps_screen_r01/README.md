# Conditional DINO patch maps

The aligned conditional-map arm had the same quality F1 as the occupancy-preserving shuffled-distance control on both fixed seeds. Its mean quality-F1×10 delta was `0.0` with paired bootstrap95 `[0.0, 0.0]`.

Against the zero-map control, aligned maps had mean quality-F1×10 delta `-0.029976` with bootstrap95 `[-0.082421, 0.0]`. This rejects the map-localization hypothesis for this fixed reused screen. It does not measure a leaderboard gain or full patch matching.

The quality-map branch used frozen global DINO conditioning and auxiliary lowpoly/noisy/simple losses. Defect probabilities and defect thresholds were reused and asserted identical for all three quality arms. The 223 labelled good fold2 reference rows are query-disjoint supervised support.
