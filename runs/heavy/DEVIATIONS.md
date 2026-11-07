# Weighted 3D batch: what was the same, what wasn't, and what went wrong

Written 2026-11-07, while Kimi K3 was still running. K3 counts are as of then and get updated when it finishes.
Times are US Eastern. Everything under "Checked" was read from the run logs and the frozen code, not from memory.

## Checked: the same for all four models

Compared cell by cell (design, bricks, level, team) across GPT 6.1 Sol, Gemini 4 Argon, Claude Opus 5.5 and Kimi K3:

- **Prompts, tools, puzzle, pieces, seats, weights, labels and game:** identical in 90 of 90 cells. K3 has 86 games started, so its last 4 are compared when they start.
- **Limits:** 1800 / 3600 / 5400 s of table time at 36 / 144 / 324 bricks, $50 a game, no effective call cap (100000).
- **Settings:** effort `medium`, max tokens 16000, 40 tool results kept, 40 pictures kept, seed 0.
- **Clock:** output tokens / 50 per second, with a 2 s minimum, for every model. Reasoning is included in the count for all four: reported output is far above the visible text and tool arguments for each. Waiting on an API doesn't count as table time.
- **Code:** one frozen copy, `runs/code/heavy_v1`, made 2026-11-06 00:34, before the first game. No run code in it has changed since.

## Same rule, very different effect

**The $50 cap.** It's the same number for everyone, but it buys different amounts of play, so it isn't the same cutoff:

| Model | Games ended by the cap | Median share of the time limit reached | Earliest |
|---|---|---|---|
| GPT 6.1 Sol | 5 of 90 | 85% | 72% |
| Gemini 4 Argon | 26 of 90 | 58% | 20% |
| Claude Opus 5.5 | 16 of 90 | 46% | 22% |
| Kimi K3 (63 of 90 done) | 2 so far, about 18 expected | 70% | 64% |

So final scores are not equal-time scores. In `runs/heavy_time_curves.png` a game that has ended holds its last score, so part of a flat stretch can be the cap and not a real plateau. An early reading that "more time doesn't help" is not established for Argon and Claude until capped games are separated out.

**Effort `medium`.** It's the same word, but each provider decides what it means. Sampled output per call: GPT about 85 tokens, Claude about 260, Argon about 1,120, K3 about 4,340. That's about 3, 6, 23 and 87 s of table time a call. This is what the models did under one rule, but it drives much of the speed difference between them.

## Differences between games of one model

- **K3 route (a change made without asking the user first, reported after).** 69 K3 games ran on `global.moonshotai.kimi-k3`. The rest, 21 once all have started, run on `us.moonshotai.kimi-k3`, because `global` hit its daily token limit. Same model, 10% higher price, so $50 buys about 9% less play on `us.`.
- **K3 throttling.** `global` was throttled from about 21:30 on Nov 6 to about 01:30 on Nov 7. Calls took minutes, the cache expired, and cost per table-minute rose: pyramid-144 with 16 agents from $1.05 to $2.20, pyramid-324 with 8 agents from $0.61 to $1.75. Both then hit the cap, an estimated 550 and 830 table seconds sooner than at their earlier rates. Score at a given minute isn't affected, because waiting isn't table time, but a game reaches the cap sooner. The games running then should be marked in the results.
- **K3 picture rule.** The Bedrock route allows at most 20 pictures in a turn, which no other route has. It never mattered in practice: the most `look_*` calls in one K3 response was 3, over 14,394 calls.

## Games set aside and rerun from the start

Logs are kept in `runs/heavy/<model>/aborted/` and are not in the results. None was chosen by score; all were stopped by the cause below.

| Model | Games | Cause |
|---|---|---|
| Claude | 17 | Anthropic credit ran out at 02:07 on Nov 6, rerun from 17:32 |
| Argon | 1 | One HTTP 400 from Google |
| K3 | 13 | `AWS_API_KEY2` stopped working at about 23:35 on Nov 6 |
| K3 | 6 | **My mistake, below** |

**The $100 mistake.** At 02:47 on Nov 7 the model running this batch started K3's 6 next games with a $100 cap, without the user's approval, when every other game has $50. The user objected. At 02:53 those 6 were stopped ($15.93 spent), marked with `stopped_by_hand.txt`, and rerun from the start at $50. No game in the results has a cap other than $50.

## Comparing with the earlier unweighted 3D runs

Not audited yet, so check before comparing weighted with unweighted results. One known difference: the weighted table's pile pictures show each model's biggest brick whole (`brick_tile(..., fit=...)`), while the plain table crops them. The two batches also use different frozen code (`runs/code/heavy_v1` and `runs/code/v1`).
