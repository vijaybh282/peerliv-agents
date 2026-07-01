CREATE TABLE agent_cost_daily (
    day DATE NOT NULL,
    agent VARCHAR(40) NOT NULL,
    provider VARCHAR(40) NOT NULL,
    model VARCHAR(80) NOT NULL,
    deployment VARCHAR(120) NOT NULL DEFAULT '',
    purpose VARCHAR(60) NOT NULL DEFAULT 'unknown',
    run_count INT NOT NULL,
    input_tokens BIGINT NOT NULL,
    output_tokens BIGINT NOT NULL,
    total_tokens BIGINT NOT NULL,
    cost_usd DECIMAL(18,6) NOT NULL,
    missing_usage_count INT NOT NULL DEFAULT 0,
    missing_model_count INT NOT NULL DEFAULT 0,
    missing_pricing_count INT NOT NULL DEFAULT 0,
    unpriced_input_tokens BIGINT NOT NULL DEFAULT 0,
    unpriced_output_tokens BIGINT NOT NULL DEFAULT 0,
    unpriced_total_tokens BIGINT NOT NULL DEFAULT 0,
    unpriced_run_count INT NOT NULL DEFAULT 0,
    pricing_version VARCHAR(40) NULL,
    created_at_utc DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    updated_at_utc DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT PK_agent_cost_daily PRIMARY KEY (day, agent, provider, model, deployment, purpose)
);

CREATE INDEX IX_agent_cost_daily_day
ON agent_cost_daily(day);

CREATE INDEX IX_agent_cost_daily_agent_day
ON agent_cost_daily(agent, day);

CREATE TABLE agent_cost_resolution_daily (
    day DATE NOT NULL,
    agent VARCHAR(40) NOT NULL,
    resolved_count INT NULL,
    unresolved_count INT NULL,
    total_cost_usd DECIMAL(18,6) NOT NULL,
    cost_per_resolved_usd DECIMAL(18,6) NULL,
    resolution_definition VARCHAR(1000) NOT NULL,
    updated_at_utc DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT PK_agent_cost_resolution_daily PRIMARY KEY (day, agent)
);
