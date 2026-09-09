# Near-copy topology audit

The fixed tolerance covers every unique coordinate in both directions, but nearest-neighbor assignment does not produce a bijection. Both meshes contain 217,710 vertex rows and 124,983 unique coordinate classes; 92,727 rows repeat coordinates. Even after collapsing exact duplicates, 2,353/2,354 unique classes have more than one opposite candidate within tolerance, and nearest-neighbor mapping reaches only 124,980 distinct target classes. A tolerance-constrained bipartite perfect matching was not solved, so existence or nonexistence of another valid bijection remains unproven. Therefore triangle mapping is **not evaluated**: the zero face-match fields in the machine result are sentinel values produced after the failed bijection gate, not evidence that zero faces match.

The pair remains unresolved. The identical row/face counts, near-identical renders, and complete bidirectional coordinate coverage are strong candidate evidence, but insufficient for a topology certificate under the preregistered tolerance and nearest-assignment rule. No ICP, narrower tolerance, label-dependent choice, relabeling, or fold change was performed.

The other five visually reviewed pairs remain candidates described in the pinned prior review; no additional geometry scan was performed in this lane.
