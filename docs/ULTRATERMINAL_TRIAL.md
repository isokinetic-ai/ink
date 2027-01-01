# UltraTerminal trial: which tasks could train the model in our harness

December 25, 2026. Reinforcement learning (GRPO) learns only from tasks the model sometimes passes and sometimes fails. This trial
ran 50 UltraTerminal tasks (25 automation, 25 coding; ids in `tools/eval/ultraterminal_trial.json`) four times each to find out
how many of ours are like that, how long they take, and whether the grading can be trusted. How to run it: `tools/eval/README.md`.

Setup: the original Inkling 2 Mini at Q4_K on the M5 Mac, 6 runs at once, our Bash profile (each command runs in the task's
container), low reasoning, temperature 0.6, at most 40 turns and 900 s a run.

## Result

|  | Passed, as graded | Passed, corrected | Always | Sometimes | Never |
|---|---|---|---|---|---|
| Automation | 73 of 100 | 68 of 100 | 11 | 11 | 3 |
| Coding | 74 of 100 | 77 of 100 | 13 | 10 | 2 |
| All | 147 of 200 | 145 of 200 | 24 | 21 | 5 |

The last three columns count tasks, after the corrections below. All five knowledge-work tasks always passed, so that kind
needs harder examples. The mixed automation tasks are all multi-step record updates under a policy (rebooking, fulfilment,
certifications, mileage, invoices). In the one failure read closely (`autom-field-service-rebooking-012-v2`), the model missed an order or took one from the
wrong hub.

## What had to be corrected

- **Our fault, 3 runs.** Apple's `container` drops the final slash of a symlink's target when it unpacks an image. In
  `format-code-task-001425` git saw that as a change, it landed in the agent's diff, and the diff would not apply. Fixed in
  `suites/harbor.py`; replaying the four runs gives 3 passes. The task check now also fails when a container nobody touched
  yields a diff.
- **Passes that hid a mistake, 5 runs.** The automation tasks keep all state in `outputs/actions.jsonl` and forbid even temporary
  wrong changes, but the model can edit that file. All four passes of `autom-fulfillment-release-035` and one of
  `autom-field-service-rebooking-009-v2` deleted their own wrong entries, and the grader could not tell. Trained on as they are,
  these tasks would teach the model to rewrite its audit log. Before training, the log must be out of the agent's reach, or a run
  that edits it must score 0. The corrected column scores these 0. They were found by searching the traces for commands that
  write to the file, which can miss some.
- **An unfair test, 4 runs (still counted as failures).** `task_01962_5423d6` never says that a time without a `Z` or `+00:00`
  is allowed, but a hidden test requires it. Leave the task out of training.

9 of the 200 runs hit our 900 s limit (2 of them had already done the work). The tasks themselves allow 600 to 3,600 s.

## Cost

- The 200 runs took 3.0 hours: about 66 an hour. A run took a median of 3.6 minutes when it passed and 5.3 when it failed.
- Median output was about 3,900 tokens. 86% of prompt tokens came from the cache.
- So on the M5, 21 mixed tasks at 4 tries are about 1.3 hours a training step, for the runs alone. Twenty steps would be more than a
  day with the Mac fully occupied, before any training computation.
- Not measured: the training computation itself, and how fast an A100 serves these runs. The tasks also need containers, which a
  Colab notebook may not be able to run; the model could run there and the containers here.

21 tasks are too few to train on: the dataset's authors overfitted with 68. At this rate (21 of 50), finding 200 would mean
screening about 480 tasks, some 29 hours on the M5 at four tries each.

## Limits of this trial

Four tries place a task only roughly: one passed 90% of the time still shows 4 of 4 about two times in three. The Bash profile is
also not what the Neo runs every day (`--python --native-files`, no shell), so training on it would specialize a different setup.

## With the Python tool

Since December 26 the tasks also run with our everyday setup, `--python --native-files` (how it works: `tools/eval/README.md`).

- 34 of the 50 tasks fit: 21 automation or finance, 13 coding (one is `task_01962_5423d6`, which should stay out of training). The
  reference solution passes in all 34 after its files are copied out and back.
- The runner now applies the app actions and keeps their log, so with this setup editing the log can no longer hide a mistake.
  With the Bash profile it still can.
- A first try of single runs with the original model at Q4_K: 7 of 8 tasks passed, and the eighth missed one of its 21 tests. These only show that the setup works. Four runs of each
  task are needed to see which ones the model sometimes passes and sometimes fails.
- A long tool call used to end the run on a busy machine: it reaches `ink` only when complete, and `ink` gave up after 300 s of
  silence. The limit is now 30 minutes.

### Baseline: 39 tasks, four tries each

December 28, 2026, original model at Q4_K on the M4 Mac mini (32 GB), commit `bf9980a`, 4 tries at once, at most 40 turns and 75
minutes a try, otherwise as in the Bash trial. It took 9.1 hours: 113 of 156 passed. By task: 20 always, 15 sometimes, 4 never.

The 34 tasks that also ran with Bash (corrected as above):

|  | Passed with Python | Passed with Bash | Always | Sometimes | Never |
|---|---|---|---|---|---|
| Automation and finance (21) | 69 of 84 | 52 of 84 | 14 | 6 | 1 |
| Coding (13) | 34 of 52 | 34 of 52 | 5 | 7 | 1 |
| All (34) | 103 of 136 | 86 of 136 | 19 | 13 | 2 |

- The last three columns are for Python. The two setups also differed in machine, time limit (900 s for Bash) and harness version, so
  the difference is not due to the tool alone.
- The three certification tasks passed 3 of 12 (Bash: 8 of 12). The model gives a waitlisted person a renewal record, which only
  an enrolled one should get. That is its reading of the task, not a fault of the setup.
- The five added tasks passed 10 of 20. Two never pass: they need a Rust and a C++ program, which the agent can write but not build.
  The other two that never pass are `task_01962_5423d6`, whose test is unfair, and `service-hr-certifications-41828`.
- **Cut-off calls.** Five tries hit the limit of 4,096 tokens in a tool call and were told so. All went on with working calls, and
  four passed. Before the fix the model could send the same file up to three times and then copy the broken shape.
- No try edited the action log. One reached the time limit.

**An earlier run does not count.** On December 27 the mini's `ink-server` was a build of December 5, because `make ink-python`
builds only `ink`. It ignored `reasoning_budget`, and thoughts ran up to 4,096 tokens. It scored 99 of 136 on the 34 tasks: the same 69 for
automation, 30 for coding. That difference is small enough to be chance. `tools/eval/ultraterminal_run.sh` now builds both.

## More than one folder

Many tasks work in one folder and read or write another, most often `/app` and `/home/user`. Until December 27 those were left out.
Now the runner copies the other folders named in the instructions too, and `ink --add-dir` shows them to Python and the file tools.

- By their instructions, about 1,420 tasks of the dataset can now be tried, up from about 1,000. That leaves out tasks marked not for
  training, the held-out panel, the cyber split and the exploit-writing pool (`mimo_cyber`), whose programs the agent can't run.
- Of 20 such tasks picked at random from four pools, 18 grade correctly after the copy out and back. One needs a package installed, and
  in one the reference solution fails here anyway. The check leaves both out.
- Five more trial tasks fit, 39 of 50. All 39 grade correctly with this code.
- Passing this check does not mean a task suits the Python tool. Some ask for a Rust project or a shell script, which the agent can
  write but not run. Screening will show how often the model manages that.
- Excel and Word files still rule out 371 tasks.
- In a first run with the model (again with the outdated server), 6 of 10 such tasks passed. Two failures needed a compiler or a video
  tool, and in a third the model spent 35 turns decoding a video by hand. Tasks with audio or video files are now left out too.

## Python in place of a Bash tool

Since December 28 Python can run Bash commands (`--commands`), in the task's container during these runs.

- Two tasks that need a compiled Rust or C++ program had failed 4 of 4 tries. Each passed the first time with commands.
- In 8 first tries the model sent plain shell commands as Python code 7 times, so those now run as they are.
- 47 of the 50 trial tasks fit, up from 39, and all 47 grade correctly. In the whole dataset 1,994 tasks fit by their instructions. Only
  tasks with pictures, sound or video are left out, besides those marked not for training and the cyber splits.
- `ultraterminal_screen.json` lists 500 tasks to screen, and substitutes. It leaves out the trial tasks and the 12 that the `core` project holds out.
- In five containers looked at, the compilers that the task needs were already there.

### Baseline with commands: 47 tasks, four tries each

December 28, 2026, commit `134e436`, same model, machine and limits as the 39-task baseline. It took 10.8 hours: 150 of 188 passed.

|  | Passed with Python and commands | Passed with Bash | Always | Sometimes | Never |
|---|---|---|---|---|---|
| Automation and knowledge work (25) | 85 of 100 | 68 of 100 | 19 | 4 | 2 |
| Coding (22) | 65 of 88 | 66 of 88 | 10 | 11 | 1 |
| All (47) | 150 of 188 | 134 of 188 | 29 | 15 | 3 |

- The Bash numbers are the corrected ones from the first trial. Machine, time limit and harness version differ, as before.
- **Commands helped where a compiler was needed, and nowhere else measurably.** On the 39 tasks of the earlier baseline, passes went from
  113 to 119. The Rust and C++ tasks went from 0 to 7 of 8, and the other 37 from 113 to 112 of 148.
- The 8 tasks that fit only with commands passed 31 of 32.
- The three certification tasks passed 1 of 12 (3 before, 8 with Bash). They are the clearest weakness left.
- No call wrote to the action log: 20 of 1,856 calls mention it, all of them reads.
- One try ended with an error and has no trace. Six used all 40 turns, and two of those passed.

Screening of the 500 tasks started right after, on the same machine.

### Screening moved to the 1-bit model

December 29, 2026. Whether a task is "sometimes" passed depends on the model, and the one to train is the 1-bit model of the Neo. So the
screening started over with it. The first 65 tasks with the 4-bit model (17 hours, 244 tries) stay as a comparison.

It is also faster. Mac mini (M4), 2,000-token prompt, greedy, no drafts, commit `a29063c`:

| Model | One stream | Four streams | Prompt, GPU |
|---|---|---|---|
| 4-bit (`AD-Q4_K`) | 23 tokens/s | 41 | 253 tokens/s |
| 4-bit, repacked | 24 (GPU) | 44 (GPU) | 266 |
| 2-bit, repacked (`AD-IQ2_M`) | 34 | 63 | 270 |
| 1-bit (`Full-X100-k4`) | 64 | 115 | 337 |

- With a 4,000-token prompt the 1-bit model wrote 111 tokens/s in four streams, 125 in six and 131 in eight. The screening uses six.
- Batching works, but streams mostly choose different experts, so each stream adds most of its own expert work.
- Prompts took 31% of the 4-bit run. Outside them it wrote about 30 tokens/s, and about 35 at 9,000 tokens in the bench.
- **Limits.** 17 of 244 tries had used all 40 turns (12 failed), 4 all 75 minutes, and 54 replies all 4,096 tokens. A person would let the
  model finish, so the limits are now 500 turns, 4 hours, 16,384 tokens a reply and 10 minutes a command. They only end a try that is stuck.
  A single thought still ends at 1,500 tokens, after which the model continues; that is the harness default and fixed its loops.
