# Glimmer full-width Q2 g64 mixed QAT

All 52 blocks loaded. Local MLX CE was 1.83083 over the same 9,243 dev positions as Colab (1.83132, raw 4.15194, BF16 1.06386). Colab teacher agreement rose from 38.48% to 71.32%.

UltraTerminal scored 0/2 original tasks and 0/10 additional holdouts. All 12 completed in one turn with zero dispatched calls and no harness errors. BF16 scored 2/2 on the original pair with matching harness settings. No BF16 comparison was run here for the additional ten.

Direct replay at seed 100 matched prompt and completion lengths (1179/73 finance, 892/64 code). Each emitted one to=self header and ATEM invocation markers, no end-of-message transition, then end-of-turn. The server correctly kept those tokens private. Marker counts do not establish argument validity. Test constrained public tool headers on fresh generations before further training.

## Local routing and grounding probes

The original pair remained 0/2 throughout. The server's --start-bash recipient prefix alone enabled calls, but finance timed out and coding repeated a failed command 40 times. The initial qat_ground run was a control because Harbor dropped --extra-system. Forwarding is now covered by test_harbor.py.

For the debug ink binary, INK_GUARD_BASH=1 adds the actual container listing and blocks immediate retries after a failure or after two identical successful outputs. Two blocked attempts stop the episode. INK_BOOTSTRAP_BASH=1 puts the read-only listing into tool history instead, identified by an ink_bootstrap_ call ID. This setup is outside the model turn count. Both switches are off by default. The mock_guard fixture confirmed one actual false and two actual pwd executions followed by two blocks each.

qat_guard used the recipient prefix, instructions and listing. qat_boot and qat_boot_guard used the bootstrap without a forced recipient. These are diagnostics with six to eight turns and 512 tokens per turn. Nine of 16 turns in the last run truncated. The full ATEM opening replay (qat_prefix_probe.py) closed both parameters, without executing them. The replay checks formatting only. No results on the additional ten tasks are claimed for these changes.
