# PeerLiv AI Cost Rollup (Legacy Admin UI Retired)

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
  "missingUsageCount": 0,
  "missingModelCount": 0,
  "missingPricingCount": 0,
  "unpricedInputTokens": 0,
  "unpricedOutputTokens": 0,
  "unpricedTotalTokens": 0,
  "unpricedRunCount": 0,
  "pricingWarning": null,
  "resolutionItems": [
    {
      "agent": "health-nav",
      "resolvedCount": 42,
      "unresolvedCount": 8,
      "totalCostUsd": 0.123456,
      "costPerResolvedUsd": 0.002939,
      "resolutionDefinition": "Grounded useful answer, not no-result/fallback-only, and not an immediate repeated same-intent query.",
      "resolutionSignalSource": "health-nav trace metadata: resolved, noResult, resolutionReason."
    }
  ],
  "items": [
    {
      "agent": "health-nav",
      "provider": "azure_openai",
      "model": "gpt-4o-mini",
      "deployment": "gpt-4o-mini-dev",
      "rawProvider": "azure",
      "normalizedProvider": "azure_openai",
      "rawModel": "gpt-4o-mini-2024-07-18",
      "normalizedModel": "gpt-4o-mini",
      "runCount": 120,
      "inputTokens": 123456,
      "outputTokens": 45678,
      "totalTokens": 169134,
      "costUsd": 0.123456,
      "missingUsageCount": 0,
      "missingModelCount": 0,
      "missingPricingCount": 0,
      "unpricedInputTokens": 0,
      "unpricedOutputTokens": 0,
      "unpricedTotalTokens": 0,
      "unpricedRunCount": 0,
      "pricingMissing": false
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

`POST /api/internal/ai-cost/rollups?replace=true` should delete or replace
existing `langsmith` rollup rows for the payload day and affected agents before
inserting the canonical rows. The Python CLI sets this query flag when run with
`--replace`.

Budget appsettings shape:

```json
{
  "AiCost": {
    "Budgets": {
      "HealthNav": { "SoftUsdPerDay": 1.00, "HardUsdPerDay": 2.00, "EnforcementEnabled": false },
      "Moderation": { "SoftUsdPerDay": 0.25, "HardUsdPerDay": 0.50, "EnforcementEnabled": false },
      "Engagement": { "SoftUsdPerDay": 0.25, "HardUsdPerDay": 0.50, "EnforcementEnabled": false },
      "Eval": { "SoftUsdPerDay": 1.00, "HardUsdPerDay": 2.00, "EnforcementEnabled": false }
    }
  }
}
```

These are starter values only. Final budgets should be adjusted after one week
of clean rollup data. Default enforcement hook should log only and must not
block AI calls.

## Frontend status

The Angular admin page and route were retired. The backend contracts below are
retained temporarily for historical exports and reconciliation while operational
cost reporting moves to Azure Cost Management and Azure Monitor.

Models:

```ts
export interface AiCostSummary {
  fromUtc: string;
  toUtc: string;
  totalCostUsd: number;
  totalRunCount: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  missingUsageCount: number;
  missingModelCount: number;
  missingPricingCount: number;
  unpricedInputTokens: number;
  unpricedOutputTokens: number;
  unpricedTotalTokens: number;
  unpricedRunCount: number;
  pricingWarning?: string;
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
  missingUsageCount: number;
  missingModelCount: number;
  missingPricingCount: number;
  unpricedInputTokens: number;
  unpricedOutputTokens: number;
  unpricedTotalTokens: number;
  unpricedRunCount: number;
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
  rawProvider?: string;
  normalizedProvider?: string;
  rawModel?: string;
  normalizedModel?: string;
  runCount: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  costUsd: number;
  missingUsageCount: number;
  missingModelCount: number;
  missingPricingCount: number;
  unpricedInputTokens: number;
  unpricedOutputTokens: number;
  unpricedTotalTokens: number;
  unpricedRunCount: number;
  pricingMissing: boolean;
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
- Show a warning when `unpricedTotalTokens > 0`, for example:
  `19.7M tokens could not be priced because model/provider mapping is missing.`
- Show model rows with `model === 'unknown'` or `pricingMissing === true` as warning/unpriced rows.
- Show `missingPricingCount` and distinguish it from `missingModelCount`.
- Show `Not available` for missing resolved counts.
- Keep eval/internal costs separate from production agents.
- Do not display sensitive health text.
- Include resolution definitions so cost-per-resolved is not misleading.
- Compute resolved counts from root request trace metadata only. Do not use child
  LangSmith LLM/tool runs for `resolvedCount`; costs remain aggregated from LLM
  token usage runs.

Resolution definitions:

- health-nav: grounded useful answer, not no-result/fallback-only, and not an immediate repeated same-intent query.
- moderation: AI decision was not overturned by human review.
- engagement: outreach led to an attributable reply/conversion.
- eval: internal evaluation, excluded from business cost-per-resolved.
