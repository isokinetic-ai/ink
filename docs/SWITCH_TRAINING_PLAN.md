# Training the switch between a small and a larger model

December 30, 2026. Status: plan, nothing trained yet. It replaces hand-picked triggers (`--helper-unsure`, `--helper-random`, `--helper-thinks`,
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

## What is optimised

Expected cost of a task = Neo seconds + F if it fails. Seconds come from the tokens each model reads and writes, and its measured speeds, not from the
test machine's clock. F is how many seconds a failure is worth. From the table, 4-bit alone beats the small model alone only when F is above about
two hours, so F decides the answer. The chance of passing and the seconds are therefore learned separately, and F can be changed without training again.
Results are reported as the whole curve of pass rate against seconds.

## The decision

Before each turn: who writes it, the small model or the larger one. Later, the same at the end of a thought. The input is what the small model
already computes: its hidden states over the last turn, plus a few counts (turn, tokens so far, unsure tokens, repeats, tool errors, who wrote the last
turn). The output for each choice: chance of passing, and seconds still to come. Start with a linear model, and use a small network only if it wins on held-out tasks.

## Data

Every try is random on purpose: it draws which stretches of turns the larger model takes (none, all, the start, the end, or a piece in the middle, of random length), and logs the odds.
One set of tries then says what helping early, late, briefly or for long does, without choosing in advance. There is no need to rebuild a
container in the middle of a task.

- **Tasks:** split by family into training and held-out before anything is collected. Held-out tasks are never looked at while choosing. The twelve above have
  been used for choices, so they go to training. Leave out `task_01962_5423d6` (unfair test). Tries ended by infrastructure errors are redone.
- **A cheaper second label:** for each turn of these tries, how far 4-bit would have written something else (`ink-tool force`). It has a value
  at every token, a pass only one per try. It is for warming up the predictor, and never counts as success.

## Steps, and when to stop

1. **End points.** Small alone, 4-bit alone and 2-bit alone with light skipping, same machine, limits and seeds. 2-bit writes 9.5 tok/s on the Neo, so if
   it passes nearly as often as 4-bit, it replaces it as the larger model, and may beat any switching. Stop if no larger model passes at least 15
   points more than the small one.
2. **Random tries.** About 40 training tasks, 15 tries each (600). First question: does any amount of help short of all of it raise the pass rate? If
   not, switching has no room to win, and the work goes into training the small model on 4-bit's turns.
3. **Fit and check offline.** Leave out one task family at a time. The predictor has to beat both the unsure count and a predictor that knows only
   the turn number. If it doesn't, collect more or stop; no live test.
4. **Improve.** Run the learned policy with some randomness left in, add those tries, fit again. Two rounds.
5. **Held-out test, once.** 40 tasks, 4 tries, four arms: small alone, larger alone, learned, and random switching with the same share of larger-model
   tokens. With 160 tries an arm, differences of about 15 points show and 5 do not. The learned policy must beat the random one.
6. **Reinforcement learning on both.** Only then train the small model with the same cost, so that it needs less help.

## Cost

The M5 finished 24 small-model tries in an hour. So 600 random tries are about 25 hours and the held-out test about 27. Tasks may be the limit: the runner has 51
prepared plus those from the screening, and 80 are needed. More have to be prepared first.
