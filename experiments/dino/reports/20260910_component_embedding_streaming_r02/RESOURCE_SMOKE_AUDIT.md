# Independent r02 resource smoke audit

**PASS.** Both actual configs provide every runtime-accessed field. Resource smoke completed 16/16 in 10.177 seconds, labels were unread, no fit occurred, and peak CUDA allocation was 446,228,480 bytes.

Every output ID and artifact record/hash matches. All registered descriptor fields have exact values versus the original resource. The sole dtype difference is the documented `slot_valid`: streaming/full output is `uint8`, while the earlier resource stores equivalent boolean values. `object_available`, absent from the earlier descriptor resource, matches the corresponding full-render input for every item. This closes the actual-schema failure from r01.

The full config uses the same runner and fields, exact ordered 3074 IDs, and enables the terminal renderer-completion/full-record equality gate. It is ready for launch.
