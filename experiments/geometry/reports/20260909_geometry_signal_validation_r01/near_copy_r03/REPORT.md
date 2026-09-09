# Fixed-tolerance perfect matching audit

Completed in1.589s CPU, peakRSS513.125MiB. Source/config/input hashes were written before execution; prior r02 unchanged. No labels, ICP, tolerance search, classifier fit or fold edits.

**A tolerance-constrained perfect coordinate-class matching exists.** Both meshes have124983 exact-unique coordinate classes. The radius graph at the unchanged relative tolerance1e−5 of the common bbox diagonal contains128676 edges:122630 A-classes have a singleton candidate,2353 have multiple candidates, maximum degree9. `scipy.sparse.csgraph.maximum_bipartite_matching` matches all124983 classes bijectively. A tiny augmenting-path case checks row-to-column API semantics before the real graph.

Common bbox diagonal1.3723463188; absolute tolerance1.3723463188e−5. Under the selected matching, mean raw displacement1.41447e−7 and maximum4.11642e−6 (normalized maximum2.99955e−6), safely within the predeclared tolerance. This resolves r02's nearest-neighbor collision limitation for **existence of a point-class bijection**.

## Triangle multisets under this ONE matching

Each mesh has230329 triangle instances. Exact coordinate classes collapse duplicated coordinate rows; cyclic permutations preserve winding, while sorting all3indices ignores winding. Multiplicities are retained.

| Comparison | Matching instances | Unmatched instances in EACH mesh | Complete equality |
|---|---:|---:|---|
| Unoriented triangle multiset |205425|24904|No|
| Oriented cyclic multiset |205423|24906|No|
| Globally reversed cyclic multiset |48|230281|No|

The selected bijection therefore does NOT give identical triangle multisets. This is NOT a proof that no alternative allowed coordinate bijection preserves topology: the matching solver optimizes only cardinality, and ambiguous classes can be exchanged without considering faces. It also does not certify identity of original duplicated vertex incidences, materials, attributes, or surfaces. Do not call it exhaustive mesh isomorphism or use it to relabel the pair.

Primary artifacts: results.json; matching.npz records the selected A-unique→B-unique indices and both unique-coordinate arrays, SHAee418ee106fb562fcee5a819fb5ffc7314e0c70774a2f5c7facc72e049ba2114. Exact command and input pins are in command.txt/config.json. The pair remains strong rendered/point-set near-copy evidence, with full mesh equivalence unresolved.
