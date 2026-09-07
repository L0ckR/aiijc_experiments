# Next semantic source: feasibility verdict

Registry/ANALYSIS audit: Qwen3-VL has only been discussed as VLM3 base, no local Qwen3 runs found. ANALYSIS lines365/373 explicitly leave aligned semantic text prompting untested. FrozenQwen2prefill is not generated reasoning: final text tokens condition on image and definitions, causal image states cannot see later definitions. Neither it nor supervised patch queries evaluates aligned image-text prototypes.

Official Qwen3-VL4B-Instruct exists, Apache2.0, revisionebb281ec70b05090aa6165b016eac8ec08e71b17. HF API blob sizes4967229296+3908490048=8875719344B(8.27GiB): exceeds current7.7GiB disk even before runtime. OfficialFP8 revisionfefbb44cbcce8d1bb7e20b920b94f77432b3446d exists, weights5366863440+654372016=6021235456B(5.61GiB). Config text36layers2560width; vision24layers1024width,16patch/2merge,DeepStack[5,11,17]. Requires newer isolated Transformers>=4.57.0. The4.57finegrainedFP8 documentation requires compute capability>=9; RTX4070TiSUPER is8.9. Therefore cannot promise this official directFP8 route within1hour. NF4fromBF16 does not avoid source download disk; FP8CPUdequantize or alternatequantizedcheckpoint needs separatetestedloading provenance, not assume it works. No large weights downloaded.

Prioritize ONE bounded contrast: frozen SigLIP2 aligned text-prototype bank appended to originalFrozenViewHead. Official google/siglip2-so400m-patch16-384 Apache2.0 checkpoint exists revisiondd658faac399427308559e2c3ac1e99cbe43845d, singleFP32 safetensors4544267488B(4.23GiB). Text27layers1152width,projection1152,256000vocab; vision27layers1152width384 input. Disk fits with~3.5GiB remaining; fullmodelBF16weights~2.12GiB, conservative smoke cap6GiB planned, runtime unmeasured. Can encode text once then release model; all3074images already cached so nofullvisualextraction required IF alignment smoke succeeds.

Predeclared gate: first16train compare HF image embedding normalized directions with first1152cachedSigLIP features from identicalnormalization/framing; verify intended matchingtower rather than assume dimensions imply alignment. Need at least highcosine and matchingretrievalranking; numericaltolerance fixedbeforeGPU after checking historicalFP16precision. If incompatible, stop (do not silently reuse misalignedfeatures).

Prototype bank fixedbefore labels: two positive andtwo contrasting descriptions per11criterion, normalmap/render phrasing. Avoid naive negation: use coherent singleobject vs unrelatedobjects, smoothcontinuoussurface vs facetedcoarsesurface, completevisibleobject vs occludedpartialobject, volumetricsolid vs flatopensheet. Normalize textembeddings, dotwith eachsixcachedattnpoolvectors, retain all6view×44similarities; no screenpromptsearch. Head train1553,cal500,screen1021,8epochs batch64 seeds42/43, samegeometryandBCE. Matched actualsemanticbank vs deterministic norm-matchedrandomdirections withsame264features/head, alsooriginalnoauxbaseline. This tests text-derived inductiveprior vs arbitraryprojectioncapacity, not new visual information: dotproducts are deterministicprojectionsofthealreadycachedimagevectors. Cannot promise a largegain. CPUhead should take minutes; GPUtextencodeand16imagegate short, modeldownloaddependent; total1hourfeasible contingentnetwork/alignment, not measured.

Primary sources:
https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-FP8
https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-FP8/raw/main/config.json
https://github.com/QwenLM/Qwen3-VL
https://huggingface.co/docs/transformers/v4.57.0/en/quantization/finegrained_fp8
https://huggingface.co/google/siglip2-so400m-patch16-384
Metadata sizes queried via https://huggingface.co/api/models/<model>?blobs=true . No model inference, quality metrics or training performed. Implementation only after root acknowledgement.
