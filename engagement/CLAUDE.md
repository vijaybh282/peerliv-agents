# PeerLiv Engagement Agent

Scheduled proactive agent for matching unanswered posts to semantically relevant members and queueing personalised outbound email notifications through the PeerLiv API.

Run locally:

```bash
uvicorn app.main:app --reload --port 8002
```

Manual trigger:

```bash
curl -X POST http://localhost:8002/v1/engagement/run
```
