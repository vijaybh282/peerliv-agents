# Moderation review prototype: LangGraph checkpointing and human-in-the-loop

A moderation decision that pauses for a person and resumes later from a checkpoint, even after a
restart.

**This is a prototype.** Nothing in the moderation service, the PeerLiv API or any deployment uses it.
The live system keeps its review queue in SQL and its conversation state in the API.

```
classify -> confident ----------------------------------------> apply
         -> unsure or crisis -> alert_if_urgent -> human_review -> apply
                                                   (interrupt)
```

## Run it

From `peerliv-agents/prototypes`:

```bash
pip install -r moderation_review/requirements.txt
python -m moderation_review.cli submit 1 "Cinnamon cures diabetes, stop your medication"
python -m moderation_review.cli answer 1 remove --reviewer asha
python -m pytest moderation_review/tests
```

Each command is a separate process, so the answer resumes a review that an earlier process paused.
The classifier is a few phrase rules standing in for the model: no API key, same result every time.

## What it demonstrates

| Question | How it is handled | Where |
| --- | --- | --- |
| How does a graph pause for a person? | `interrupt()` in one node, resumed with `Command(resume=...)` | `graph.py` |
| What identifies a paused run? | `thread_id`, here one per post | `graph.py`, `service.py` |
| What runs again on resume? | The interrupted node, from its first line. It only asks; the alert is in the node before it | `graph.py` |
| What if a step fails halfway? | `invoke(None)` continues from the last checkpoint, and effects are keyed so they happen once | `service.recover`, `Store.record_effect` |
| What if two moderators answer? | An atomic claim before resuming. The checkpointer alone does not stop this | `Store.claim_review` |
| What if the same post is submitted twice? | The existing review is returned. New input on an existing thread would start it again | `service.submit` |
| Where does health data go? | State, interrupt payloads and answers hold ids and labels only. Text stays in the app database | `graph.py`, `store.py` |
| How is data deleted? | `forget` removes the thread's checkpoints and the post text | `service.forget` |

## Before this could be real

- **Store:** SQLite is one file on one machine. Several replicas need a shared checkpointer such as
  Postgres, which PeerLiv does not run today.
- **Effects:** "once" holds here because the effect is a database row. An email or API call needs an
  idempotency key the receiver honours, usually through an outbox.
- **Claims:** if a process dies between claiming and resuming, only the same reviewer can retry. A real
  system needs claims that expire.
- **State changes:** paused threads outlive deployments, so renaming a node or state field needs a plan.
- **Retention:** nothing expires on its own, and `forget` deletes rows without scrubbing the SQLite file.
- **Access:** there is no authentication. A reviewer is whatever name is typed.
- **CI:** these tests are not part of the repository's CI checks.
