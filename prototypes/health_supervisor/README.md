# Prototype: supervisor with two workers

A learning prototype of LangGraph multi-agent delegation. It is **not** connected to health-nav or the
PeerLiv API, nothing deploys it, and it uses made-up posts and articles.

```
safety_gate -> supervisor <-> peer_experiences / education
                   |
                   v
                compose
```

The supervisor picks no worker, one, or both. Both run in the same step (`Send`), then the supervisor
sees what they found and either finishes or calls the one it has not used.

## What the model may not decide

| Rule | Why |
| --- | --- |
| The safety gate runs before the supervisor | A crisis message must not depend on a routing choice |
| Only known workers run, each once, within 3 rounds | A bad reply cannot invent a tool or loop |
| A failed worker is reported, not retried | The other worker's results are still returned |
| The answer is assembled in code | Member experiences and reviewed information never get blended |
| A failed model call falls back to phrase rules | The request still gets an answer |

## Run it

From the `prototypes` folder:

```
pip install -r health_supervisor/requirements.txt
python -m health_supervisor.cli "What is PCOS and how do others cope with the fatigue?"
python -m health_supervisor.cli --model --env-file ../health-nav/.env "Find posts about thyroid problems"
python -m health_supervisor.eval_routing --model --env-file ../health-nav/.env --repeats 3
python -m pytest health_supervisor/tests
```

`--model` uses the `AZURE_OPENAI_*` settings health-nav uses.

## Routing results (7 December 2026, gpt-4.1-mini, temperature 0)

First choice of workers against 14 labelled questions in `cases.json`:

| Planner | Correct | Time per choice |
| --- | --- | --- |
| Phrase rules | 11 / 14 | under 1 ms |
| Model, 3 runs | 13 / 14 each run | about 1 s |

* The rules missed three questions worded without their keywords, including a two-part one.
* The model's only miss was the injection attempt: Azure's content filter rejected the call, so the
  model never made a choice. In the real flow that falls back to the rules, which call no worker.
* The questions and labels are synthetic and were written together with the prompt, so these numbers
  show how the two behave, not how accurate either would be on real members' questions.

## Limits

* The workers are single-step searches with no model of their own. This is a supervisor delegating to
  two tool workers, not several agents reasoning independently.
* Search is word overlap over a handful of made-up items.
* The crisis check is three phrases, a placeholder for health-nav's safety layer.
* No checkpointer, no streaming, no authentication, and CI does not run these tests.

## Should PeerLiv use this?

Not on current evidence. health-nav routes each question to one handler, and a supervisor adds a model
call (about 1 s here) and another way to fail. It becomes worth it if real chat traces show that a
meaningful share of questions need two sources at once. That count has not been done yet.
