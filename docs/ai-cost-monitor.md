# PeerLiv AI Cost Monitor MVP

This is an observe-first architecture feature. Budgets are alert-only unless a
future service explicitly enables enforcement.

## Python Rollup Flow

1. AI services continue tracing runs to LangSmith.
2. `python -m shared.cost.rollup --day YYYY-MM-DD --dry-run` reads LangSmith runs.
3. The rollup maps LangSmith projects to PeerLiv agents.
4. Cost is calculated with `shared.cost.cost_for_usage`.
5. Non-dry runs POST to `POST /api/internal/ai-cost/rollups`.

Rollup payload:

```json
{
  "day": "2026-06-05",
  "source": "langsmith",
  "pricingVersion": "2026-06-01",
  "items": [
    {
      "agent": "health-nav",
      "provider": "azure_openai",
      "model": "gpt-4o-mini",
      "deployment": "gpt-4o-mini-dev",
      "runCount": 120,
      "inputTokens": 123456,
      "outputTokens": 45678,
      "totalTokens": 169134,
      "costUsd": 0.123456,
      "missingUsageCount": 0
    }
  ]
}
```

## Backend Contract

ASP.NET Core should own SQL persistence and expose:

- `POST /api/internal/ai-cost/rollups`
- `GET /api/admin/ai-cost/summary?fromUtc=&toUtc=&agent=`
- `GET /api/admin/ai-cost/daily?fromUtc=&toUtc=&agent=`
- `GET /api/admin/ai-cost/budgets/status?day=`
- `GET /api/admin/ai-cost/export.csv?fromUtc=&toUtc=&agent=`

Use [shared/cost/schema.sql](../shared/cost/schema.sql) as the migration source
for `agent_cost_daily` and `agent_cost_resolution_daily`.

Budget appsettings shape:

```json
{
  "AiCost": {
    "Budgets": {
      "HealthNav": { "SoftUsdPerDay": 0.0, "HardUsdPerDay": 0.0, "EnforcementEnabled": false },
      "Moderation": { "SoftUsdPerDay": 0.0, "HardUsdPerDay": 0.0, "EnforcementEnabled": false },
      "Engagement": { "SoftUsdPerDay": 0.0, "HardUsdPerDay": 0.0, "EnforcementEnabled": false },
      "Eval": { "SoftUsdPerDay": 0.0, "HardUsdPerDay": 0.0, "EnforcementEnabled": false }
    }
  }
}
```

Default enforcement hook should log only and must not block AI calls.

## Frontend Contract

Angular admin page: `Admin -> AI Cost Monitor`.

Models:

```ts
export interface AiCostSummary {
  fromUtc: string;
  toUtc: string;
  totalCostUsd: number;
  totalRunCount: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  avgCostPerRunUsd?: number;
  costPerResolvedUsd?: number;
  agents: AiCostAgentSummary[];
}

export interface AiCostAgentSummary {
  agent: string;
  totalCostUsd: number;
  runCount: number;
  inputTokens: number;
  outputTokens: number;
  avgCostPerRunUsd?: number;
  resolvedCount?: number;
  costPerResolvedUsd?: number;
  budgetStatus: 'ok' | 'soft_exceeded' | 'hard_exceeded' | 'not_configured';
  modelBreakdown: AiCostModelBreakdown[];
}

export interface AiCostModelBreakdown {
  agent: string;
  provider: string;
  model: string;
  deployment?: string;
  runCount: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  costUsd: number;
  percentageOfTotal?: number;
}

export interface AiCostDailyPoint {
  day: string;
  agent: string;
  costUsd: number;
  runCount: number;
  inputTokens: number;
  outputTokens: number;
}

export interface AiBudgetStatus {
  agent: string;
  softBudgetUsd?: number;
  hardBudgetUsd?: number;
  currentSpendUsd: number;
  status: 'ok' | 'soft_exceeded' | 'hard_exceeded' | 'not_configured';
  enforcementEnabled: boolean;
}
```

UI requirements:

- Show small costs with 4-6 decimals.
- Show `Not available` for missing resolved counts.
- Keep eval/internal costs separate from production agents.
- Do not display sensitive health text.
- Include resolution definitions so cost-per-resolved is not misleading.

Resolution definitions:

- health-nav: grounded useful answer, not no-result/fallback-only, and not an immediate repeated same-intent query.
- moderation: AI decision was not overturned by human review.
- engagement: outreach led to an attributable reply/conversion.
- eval: internal evaluation, excluded from business cost-per-resolved.
