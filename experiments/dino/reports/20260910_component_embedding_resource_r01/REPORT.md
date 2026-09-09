# Component embedding resource — completed

All16 fixed train objects passed. No labels, classifier fitting, score or full extraction.

Encoding-loop time 29.973285s (excludes model loading and initial pin checks); peak allocated CUDA 446228480bytes (0.416GiB), RTX4070TiSUPER.89 geometric groups,88 visual-valid; one all-six-empty group remains geometrically present but zero-token/visual-valid=false in botharms.34 empty COMPONENT views are skipped and receive zero weight. All6 nativeWHOLE views are encoded, including any blank whole views.

Nativewhole repeat maxabs0 across96views. Freshorganizer versus existingcache actualmaxabs0/normdiff0 across96views, cosine minimum0.99999988079 (floating arithmetic). The predeclared cosine gate alone does not imply exactness; observed absolute comparison did on these16objects. Both stored/fresh descriptors use float16 thenfloat32 as documented.

Every numeric output is finite; shapes/IDs/hashes/empty slots rechecked. Saved float32 weights are bitexact to the prescribed float64 foreground-occupancy normalization castfloat32. Maximum float32 row-sum roundoff 1.19209289551e-07; the first report checker used an overly strict1e-7 sum assertion (oneULP violation), preserved in completion_audit_attempt1.json. This is not a changed resource gate; original runner/config/tolerances remain untouched.

## Future matched head inputs

Common organizerRGB6 cached1536 tokens +9group1536 visualtokens +same9 original centroid/size/area/geometricavailability and separatevisualvalid mask. Control pools nativeWHOLEgray descriptors with each group's foregroundfraction weights; candidate pools own-groupgray descriptors using identical weights. Empty component directions never contribute. The intervention is component isolation PLUS own framing. Original relative locations/scales survive only as scalar metadata; no claim visual positions preserved. Nativegray images are not organizerRGB inputs.

Peritem NPZ: item_id; organizer_features float16[6,1536];whole_features float16[6,1536];group_view_features float16[9,6,1536];control_tokens/candidate_tokens float32[9,1536];visibility_weight/occupancy float32[9,6];visual_valid bool[9];original slot_centroid,slot_size,slot_area_fraction,slot_valid. No downstream learned scaler fitted.

Results SHA `948688e2ec7442bafb1f7254768b1986be421a96316cf6c0c34a86d4dc8706f7`. Source `4afe6c7a8f5d5925503b549c33d253568f41f6aa15be4f889eb3ee991b50227c`; config `1549bf9736fb07142ee4513e8d81a3c2981dcc78d7297865507483e0b42550d2`. Resource feasibility is not predictive gain.
