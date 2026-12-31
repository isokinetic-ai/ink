# Training a small model that can call a larger one

December 30, 2026. Status: plan, second version, nothing trained yet. Reinforcement learning
(RL) on whole tasks, with both models taking part from the start. It replaces hand-picked triggers (`--helper-unsure`, `--helper-random`, `--helper-thinks`,
background in `NEO_FULL_MODEL.md`, "Borrowing a larger model").

## Why rules are not enough

Twelve UltraTerminal tasks, each counted equally. Neo writing time is worked out from tokens at 26 tok/s for the healed mix (an estimate) and
2.2 for 4-bit. Reading is left out, and it costs 4-bit more.

| | Tries | Passed | Tokens a try | By 4-bit | Neo writing time |
|---|---:|---:|---:|---:|---:|
| small model alone | 24 | 46% | 13,900 | 0 | 9 min |
| 4-bit thinks when unsure (`--helper-thinks`, 15) | 24 | 46% | 12,400 | 29% | 33 min |
| 4-bit alone (other machine, 40 turns at most) | 48 | 73% | 5,200 | all | 39 min |

- 4-bit needs far fewer tokens and turns (12 against 31). A helper that writes 3,600 tokens costs nearly as much as 4-bit doing everything.
- The unsure count told failed from passed tries over 90% of the time on the tries its limit was chosen on, and 71% on these new ones.

## Goal

**Shortest time on the Neo at the larger model's pass rate.** As little as possible is left to the larger model, but not at the price of failed tasks.

- Cost of a try = Neo seconds + F if it fails. Seconds come from the tokens each model reads and writes and its measured speeds, not from the
  test machine's clock.
- F, the seconds a failure is worth, isn't guessed. It goes up between rounds while the pass rate is more than 5 points below the larger model's, and down when
  it is above. In the table, 4-bit alone beats the small model alone only when F is above about two hours, so a fixed guess would decide the result.

## Why one training and not two

When to ask depends on what the small model can do, and that changes as it learns. A switch trained first for a fixed small model would be out of date after
the small model's own training. So asking for the larger model is an action of the small model, and a training try is a whole task with both.

| Part | Learns | Trained from |
|---|---|---|
| Asking: a small head on the small model's hidden states, read before each turn | who writes the next turn | cost of the whole try |
| Small model: LoRA adapter on the healed mix | to do more itself, to leave a history that is quick to take over, to follow through on the larger model's turns | the same cost, on the tokens it wrote itself, and the larger model's probabilities on those tokens |
| Critic: same inputs as the asking head | chance of passing and seconds to come | all tries. Only used in training, to tell a good decision from a lucky one |
| Larger model | nothing at first | fixed, so only one side moves |

- The larger model's probabilities give a signal at every token, a pass only one per try. They steer the small model but never count as success.
- Tokens the larger model wrote are context, not something the small model is trained to repeat. That could be tried later.
- The asking head also gets a few counts: turn, tokens so far, unsure tokens, repeats, tool errors, who wrote the last turn. It starts linear.

## Steps, and when to stop

0. **Tasks.** 80 that can be graded fairly: 40 for training, 40 held out, split by family before anything is collected. The twelve above go to training,
   without `task_01962_5423d6` (unfair test). A task whose log or tests the agent can edit scores 0 when it does, or RL will learn exactly that.
1. **End points.** Small alone, 4-bit alone and 2-bit alone with light skipping, on the training tasks, same machine, limits and seeds. This picks the larger model.
   2-bit writes 9.5 tok/s on the Neo against 2.2, so if it passes nearly as often it wins, perhaps even over any switching.
   *Stop if no larger model passes at least 15 points more than the small one.*
2. **Random asking,** 600 tries. Each draws which turns the larger model takes (none, all, the start, the end, a piece in the middle) and logs the odds.
   This is the warm start for the critic and the asking head. Both are checked on task families left out of the fit, against the unsure count and against
   the turn number alone. *If only full takeover raises the pass rate, asking has no room yet: go to step 4 with the small model alone.*
3. **RL on asking.** Both models fixed, some randomness kept, about 160 tries a round. One choice per turn is far easier to learn than how to write, so this
   comes first and shows early whether the setup learns at all. *Stop after two rounds without a lower cost on left-out families.*
4. **RL on asking and the small model together.** Each round: 160 tries, update the adapter and the head, check. The adapter is held close to where it started, and
   the coding questions and the general texts from healing are checked each round, so that it doesn't get better at these tasks and worse at the rest.
   *Stop when the cost on left-out families stops falling, or either check drops by more than chance.*
5. **Held-out test, once.** 40 tasks, 4 tries, four arms: untrained small model alone, larger model alone, the trained pair, and the trained small model with random asking at
   the same share. With 160 tries an arm, differences of about 15 points show and 5 do not. Then the trained pair runs on a real Neo.
6. **Later: train the larger model too,** for short, clear handovers. Both are versions of the same model, so one adapter might serve both.

## Cost

- **Tries:** the M5 finished 24 small-model tries in an hour. Step 2 is about 25 hours, a round of 160 about 7, the held-out test about 27.
  Step 1 with two tries a task is 240 tries, about 10 hours at that rate, but 4-bit and 2-bit speeds with these limits haven't been measured.
- **Updates:** not measured for whole tries. Healing the mix ran on the M5 at about 16 s a step with windows of 1,536 tokens. A round has about 2.2 million tokens,
  so training on all of it could take as long as collecting it. Training on parts around the decisions would be cheaper.
- Ten rounds would then be several days of the M5. **Measure one update before step 4** and decide there between the M5 and a rented GPU.

## To build

- Hidden states of the last turn from `ink-server`, and a head that decides there. Random asking in `ink`, with its odds in the trace.
- An adapter trainer on the healed mix's own weights. `train_mlx_lora.py` trains on the 4-bit model and its `grpo` format only weights
  finished tries, it isn't online RL. `train_dense_2bit.py` already trains through the 1-bit experts.
- Adapter and helper in one server: today a helper can't be combined with LoRA. Two servers do for training, the Neo needs one.
- Mixed expert sizes in one packed file, so that the healed mix runs on the Neo at all.
