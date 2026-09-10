# Approved DINOv2-Lreg multilayer layout audit

PASS, no malformed control found. `extract_dinov2_views.intermediate_descriptor` writes fourCLS1024chunks followed by fourpatch-mean1024chunks. `screen_feature_ideas.mask_earlier_blocks` correctly keeps chunks3and7, not contiguous last2048. The sole completed manifest with last_layer_only=true found in the experiment inventory is dinolreg_multilayer_control.

Actual label-free comparison aligned all3074 uniqueIDs between `data/dinov2_lreg336_multilayer_screen` (3074×6×8192float16) and `data/dinov2_lreg336_screen` (3074×6×2048float16). All3074multilayer rows nonzero/finite. Across37,773,312 retained descriptor values, **maxabs0, RMS0, zero differing values**. FinalCLS and finalpatchmean match the single-layer cache exactly. Full masked8192control equals explicit chunks3and7 construction exactly. Configs have identical336/B2/ImageNet normalization/nativeorganizer input and approved DINOv2-Lreg backbone.

Already measured multilayer full8192 scores13.031226/13.095559 versus correct zeroedcontrol12.765026/13.153508: deltas+.266200/−.057948, inconsistent across seeds. Historical408selected geometry and reusedscreen remain limitations. This does not reveal a corrected-control breakthrough.

Mean per-view L2norms of chunks0..7:19.1182,19.6671,16.9463,21.6538,20.2484,18.5891,14.5274,13.6211. Non-identical norms are expected for distinct representations/pooledtokens; they do not prove a pooling bug or justify calling arbitrary renormalization a new representation. No training or new classifier metric was computed here; listed scores are existing results.

Source and input hashes were pinned before this bounded descriptive comparison in config.json; actual results and source/config hashes in results.json. DINOv3 remains stopped by known user license policy, not runtime failure; no DINOv3 resource was prepared or launched. Original invalidpartial DINOv3 cache remains untouched.
