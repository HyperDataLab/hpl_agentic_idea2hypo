// Projects, members and run records in D1 (migrations/). Who may see what is decided here: a person sees a
// project, and its runs, only when their email is among the project's members.

/** The part of D1's API this module uses, so tests can run it on node:sqlite. */
export interface Statement {
  bind(...values: unknown[]): Statement;
  all<T = Record<string, unknown>>(): Promise<{ results: T[] }>;
  first<T = Record<string, unknown>>(): Promise<T | null>;
  run(): Promise<{ meta: { changes: number } }>;
}
export interface Database {
  prepare(query: string): Statement;
  batch(statements: Statement[]): Promise<unknown[]>;
}

export const PROJECT_STATUSES = ['researching', 'completed', 'archived'] as const;
export type ProjectStatus = (typeof PROJECT_STATUSES)[number];

export interface Project {
  id: string;
  name: string;
  description: string;
  owner_email: string;
  member_emails: string[];
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
}

export const RUN_KINDS = ['research', 'experiment', 'external'] as const;
export type RunKind = (typeof RUN_KINDS)[number];

export interface RunRecord {
  run_id: string;
  project_id: string;
  /** research: stage 1 (idea to hypotheses); experiment: stage 2, one hypothesis of a parent run. */
  kind: RunKind;
  parent_run_id: string | null;
  hypothesis_id: string | null;
  topic: string;
  review_mode: string;
  domains: string[];
  status: string;
  message: string | null;
  last_seq: number;
  cost_usd: number | null;
  created_by: string;
  created_at: string;
  updated_at: string;
}

interface ProjectRow {
  id: string;
  name: string;
  description: string;
  owner_email: string;
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
  members: string | null;
}
interface RunRow {
  id: string;
  project_id: string;
  kind: RunKind;
  parent_run_id: string | null;
  hypothesis_id: string | null;
  topic: string;
  review_mode: string;
  domains: string;
  status: string;
  message: string | null;
  last_seq: number;
  cost_usd: number | null;
  created_by: string;
  created_at: string;
  updated_at: string;
}

const PROJECT_SELECT = `SELECT p.id, p.name, p.description, p.owner_email, p.status, p.created_at, p.updated_at,
  (SELECT group_concat(m.email, ',') FROM project_members m WHERE m.project_id = p.id) AS members
  FROM projects p`;

function toProject(row: ProjectRow): Project {
  return {
    id: row.id,
    name: row.name,
    description: row.description,
    owner_email: row.owner_email,
    member_emails: row.members ? row.members.split(',').sort() : [],
    status: row.status,
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

function toRun(row: RunRow): RunRecord {
  let domains: string[] = [];
  try {
    const parsed: unknown = JSON.parse(row.domains);
    if (Array.isArray(parsed)) domains = parsed.map(String);
  } catch {
    domains = [];
  }
  return {
    run_id: row.id,
    project_id: row.project_id,
    kind: row.kind,
    parent_run_id: row.parent_run_id,
    hypothesis_id: row.hypothesis_id,
    topic: row.topic,
    review_mode: row.review_mode,
    domains,
    status: row.status,
    message: row.message,
    last_seq: row.last_seq,
    cost_usd: row.cost_usd,
    created_by: row.created_by,
    created_at: row.created_at,
    updated_at: row.updated_at,
  };
}

/** An account of a literature source (sourceSettings.ts), with its key: only the Worker and the engine see this. */
export interface SourceAccountRecord {
  id: string;
  source: string;
  label: string;
  email: string;
  api_key: string;
  enabled: boolean;
  position: number;
  created_by: string;
  updated_by: string;
  created_at: string;
  updated_at: string;
}
interface SourceAccountRow extends Omit<SourceAccountRecord, 'enabled'> {
  enabled: number;
}

const toSourceAccount = (row: SourceAccountRow): SourceAccountRecord => ({ ...row, enabled: Boolean(row.enabled) });

/** The lab's shared model (sharedLlm.ts, D1 shared_llm), with its key: only the Worker sees this. */
export interface SharedLlmRecord {
  base_url: string;
  api_key: string;
  model: string;
  role_models: Record<string, string>;
  enabled: boolean;
  updated_by: string;
  updated_at: string;
}
interface SharedLlmRow extends Omit<SharedLlmRecord, 'enabled' | 'role_models'> {
  enabled: number;
  role_models: string;
}

function roleModels(text: string): Record<string, string> {
  try {
    const parsed = JSON.parse(text) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return Object.fromEntries(Object.entries(parsed).filter(([, v]) => typeof v === 'string' && v)) as Record<string, string>;
  } catch {
    return {};
  }
}

export const normalEmail = (email: string) => email.trim().toLowerCase();

export class Store {
  constructor(
    private readonly db: Database,
    private readonly now: () => string = () => new Date().toISOString(),
  ) {}

  async isMember(projectId: string, email: string): Promise<boolean> {
    const row = await this.db
      .prepare(`SELECT 1 AS ok FROM project_members WHERE project_id = ? AND email = ?`)
      .bind(projectId, normalEmail(email))
      .first<{ ok: number }>();
    return Boolean(row);
  }

  /** The person's projects, newest first. */
  async listProjects(email: string): Promise<Project[]> {
    const { results } = await this.db
      .prepare(
        `${PROJECT_SELECT} WHERE p.id IN (SELECT project_id FROM project_members WHERE email = ?) ORDER BY p.created_at DESC`,
      )
      .bind(normalEmail(email))
      .all<ProjectRow>();
    return results.map(toProject);
  }

  async getProject(id: string): Promise<Project | null> {
    const row = await this.db.prepare(`${PROJECT_SELECT} WHERE p.id = ?`).bind(id).first<ProjectRow>();
    return row ? toProject(row) : null;
  }

  async createProject(input: { id: string; name: string; description: string; owner: string }): Promise<Project> {
    const now = this.now();
    const owner = normalEmail(input.owner);
    await this.db.batch([
      this.db
        .prepare(
          `INSERT INTO projects (id, name, description, owner_email, status, created_at, updated_at)
           VALUES (?, ?, ?, ?, 'researching', ?, ?)`,
        )
        .bind(input.id, input.name, input.description, owner, now, now),
      this.db
        .prepare(`INSERT INTO project_members (project_id, email, added_at) VALUES (?, ?, ?)`)
        .bind(input.id, owner, now),
    ]);
    return (await this.getProject(input.id)) as Project;
  }

  async updateProject(
    id: string,
    fields: { name?: string; description?: string; status?: ProjectStatus; owner_email?: string },
  ): Promise<void> {
    const sets: string[] = [];
    const values: unknown[] = [];
    if (fields.name !== undefined) (sets.push('name = ?'), values.push(fields.name));
    if (fields.description !== undefined) (sets.push('description = ?'), values.push(fields.description));
    if (fields.status !== undefined) (sets.push('status = ?'), values.push(fields.status));
    if (fields.owner_email !== undefined) (sets.push('owner_email = ?'), values.push(normalEmail(fields.owner_email)));
    const now = this.now();
    const statements = [
      this.db.prepare(`UPDATE projects SET ${[...sets, 'updated_at = ?'].join(', ')} WHERE id = ?`).bind(...values, now, id),
    ];
    // A new owner is always a member.
    if (fields.owner_email !== undefined)
      statements.push(
        this.db
          .prepare(`INSERT OR IGNORE INTO project_members (project_id, email, added_at) VALUES (?, ?, ?)`)
          .bind(id, normalEmail(fields.owner_email), now),
      );
    await this.db.batch(statements);
  }

  async addMember(projectId: string, email: string): Promise<void> {
    await this.db
      .prepare(`INSERT OR IGNORE INTO project_members (project_id, email, added_at) VALUES (?, ?, ?)`)
      .bind(projectId, normalEmail(email), this.now())
      .run();
  }

  async removeMember(projectId: string, email: string): Promise<void> {
    await this.db
      .prepare(`DELETE FROM project_members WHERE project_id = ? AND email = ?`)
      .bind(projectId, normalEmail(email))
      .run();
  }

  async deleteProject(id: string): Promise<void> {
    // D1 enforces foreign keys, but delete children explicitly so it holds without them too.
    await this.db.batch([
      this.db.prepare(`DELETE FROM runs WHERE project_id = ?`).bind(id),
      this.db.prepare(`DELETE FROM project_members WHERE project_id = ?`).bind(id),
      this.db.prepare(`DELETE FROM projects WHERE id = ?`).bind(id),
    ]);
  }

  /** The project's runs, newest first; `kind` and `parent` (a parent run's id) narrow the list. */
  async listRuns(
    projectId: string,
    limit = 100,
    filter: { kind?: RunKind; parent?: string } = {},
  ): Promise<RunRecord[]> {
    const where = ['project_id = ?'];
    const values: unknown[] = [projectId];
    if (filter.kind) (where.push('kind = ?'), values.push(filter.kind));
    if (filter.parent) (where.push('parent_run_id = ?'), values.push(filter.parent));
    const { results } = await this.db
      .prepare(`SELECT * FROM runs WHERE ${where.join(' AND ')} ORDER BY created_at DESC, id DESC LIMIT ?`)
      .bind(...values, Math.max(1, Math.min(limit, 500)))
      .all<RunRow>();
    return results.map(toRun);
  }

  async getRun(runId: string): Promise<RunRecord | null> {
    const row = await this.db.prepare(`SELECT * FROM runs WHERE id = ?`).bind(runId).first<RunRow>();
    return row ? toRun(row) : null;
  }

  /** Highest assigned external hypothesis number, including runs offloaded from the engine. */
  async externalHypothesisOffset(projectId: string, parentRunId: string): Promise<number> {
    const row = await this.db.prepare(
      `SELECT MAX(CAST(substr(hypothesis_id, 2) AS INTEGER)) AS last
       FROM runs WHERE project_id = ? AND parent_run_id = ? AND kind = 'external'
         AND hypothesis_id GLOB 'E[0-9]*' AND substr(hypothesis_id, 2) NOT GLOB '*[^0-9]*'`,
    ).bind(projectId, parentRunId).first<{ last: number | null }>();
    return row?.last ?? 0;
  }

  async insertRun(run: {
    runId: string;
    projectId: string;
    topic: string;
    reviewMode: string;
    domains: string[];
    status: string;
    createdBy: string;
    kind?: RunKind;
    parentRunId?: string;
    hypothesisId?: string;
  }): Promise<void> {
    const now = this.now();
    await this.db
      .prepare(
        `INSERT INTO runs (id, project_id, kind, parent_run_id, hypothesis_id, topic, review_mode, domains, status,
           created_by, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ${run.kind === 'external' ? 'ON CONFLICT(id) DO NOTHING' : ''}`,
      )
      .bind(
        run.runId,
        run.projectId,
        run.kind ?? 'research',
        run.parentRunId ?? null,
        run.hypothesisId ?? null,
        run.topic,
        run.reviewMode,
        JSON.stringify(run.domains),
        run.status,
        normalEmail(run.createdBy),
        now,
        now,
      )
      .run();
  }

  /** Keeps the list in step with the run. Only the fields given change; nothing changes when nothing differs. */
  async updateRun(
    runId: string,
    fields: { status?: string; message?: string | null; lastSeq?: number; costUsd?: number | null },
  ): Promise<void> {
    const sets: string[] = [];
    const values: unknown[] = [];
    if (fields.status !== undefined) (sets.push('status = ?'), values.push(fields.status));
    if (fields.message !== undefined) (sets.push('message = ?'), values.push(fields.message));
    if (fields.lastSeq !== undefined) (sets.push('last_seq = MAX(last_seq, ?)'), values.push(fields.lastSeq));
    if (fields.costUsd !== undefined) (sets.push('cost_usd = ?'), values.push(fields.costUsd));
    if (!sets.length) return;
    await this.db
      .prepare(`UPDATE runs SET ${[...sets, 'updated_at = ?'].join(', ')} WHERE id = ?`)
      .bind(...values, this.now(), runId)
      .run();
  }

  /** Accounts of every source (or of one), in the order the engine tries them: position, then age. */
  async listSourceAccounts(source?: string): Promise<SourceAccountRecord[]> {
    const where = source === undefined ? '' : 'WHERE source = ?';
    const { results } = await this.db
      .prepare(`SELECT * FROM source_accounts ${where} ORDER BY source, position, created_at, id`)
      .bind(...(source === undefined ? [] : [source]))
      .all<SourceAccountRow>();
    return results.map(toSourceAccount);
  }

  /** The enabled accounts, keys included, for the engine. */
  async enabledSourceAccounts(): Promise<SourceAccountRecord[]> {
    const { results } = await this.db
      .prepare(`SELECT * FROM source_accounts WHERE enabled = 1 ORDER BY source, position, created_at, id`)
      .all<SourceAccountRow>();
    return results.map(toSourceAccount);
  }

  async getSourceAccount(id: string): Promise<SourceAccountRecord | null> {
    const row = await this.db.prepare(`SELECT * FROM source_accounts WHERE id = ?`).bind(id).first<SourceAccountRow>();
    return row ? toSourceAccount(row) : null;
  }

  async countSourceAccounts(source: string): Promise<number> {
    const row = await this.db
      .prepare(`SELECT COUNT(*) AS n FROM source_accounts WHERE source = ?`)
      .bind(source)
      .first<{ n: number }>();
    return Number(row?.n ?? 0);
  }

  /** A new account goes after the source's others. */
  async createSourceAccount(input: {
    id: string;
    source: string;
    label: string;
    email: string;
    apiKey: string;
    enabled: boolean;
    createdBy: string;
  }): Promise<SourceAccountRecord> {
    const now = this.now();
    const by = normalEmail(input.createdBy);
    await this.db
      .prepare(
        `INSERT INTO source_accounts (id, source, label, email, api_key, enabled, position, created_by, updated_by,
           created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, (SELECT COALESCE(MAX(position) + 1, 0) FROM source_accounts WHERE source = ?),
           ?, ?, ?, ?)`,
      )
      .bind(input.id, input.source, input.label, input.email, input.apiKey, input.enabled ? 1 : 0, input.source, by, by, now, now)
      .run();
    return (await this.getSourceAccount(input.id)) as SourceAccountRecord;
  }

  /** Only the fields given change. */
  async updateSourceAccount(
    id: string,
    fields: { label?: string; email?: string; apiKey?: string; enabled?: boolean; position?: number },
    updatedBy: string,
  ): Promise<void> {
    const sets: string[] = [];
    const values: unknown[] = [];
    if (fields.label !== undefined) (sets.push('label = ?'), values.push(fields.label));
    if (fields.email !== undefined) (sets.push('email = ?'), values.push(fields.email));
    if (fields.apiKey !== undefined) (sets.push('api_key = ?'), values.push(fields.apiKey));
    if (fields.enabled !== undefined) (sets.push('enabled = ?'), values.push(fields.enabled ? 1 : 0));
    if (fields.position !== undefined) (sets.push('position = ?'), values.push(fields.position));
    await this.db
      .prepare(`UPDATE source_accounts SET ${[...sets, 'updated_by = ?', 'updated_at = ?'].join(', ')} WHERE id = ?`)
      .bind(...values, normalEmail(updatedBy), this.now(), id)
      .run();
  }

  async deleteSourceAccount(id: string): Promise<void> {
    await this.db.prepare(`DELETE FROM source_accounts WHERE id = ?`).bind(id).run();
  }

  async getSharedLlm(): Promise<SharedLlmRecord | null> {
    const row = await this.db.prepare(`SELECT * FROM shared_llm WHERE id = 'lab'`).first<SharedLlmRow>();
    if (!row) return null;
    return {
      base_url: row.base_url,
      api_key: row.api_key,
      model: row.model,
      role_models: roleModels(row.role_models),
      enabled: Boolean(row.enabled),
      updated_by: row.updated_by,
      updated_at: row.updated_at,
    };
  }

  /** Writes the one row, whole. */
  async putSharedLlm(
    input: { base_url: string; api_key: string; model: string; role_models: Record<string, string>; enabled: boolean },
    updatedBy: string,
  ): Promise<void> {
    await this.db
      .prepare(
        `INSERT INTO shared_llm (id, base_url, api_key, model, role_models, enabled, updated_by, updated_at)
         VALUES ('lab', ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET base_url = excluded.base_url, api_key = excluded.api_key, model = excluded.model,
           role_models = excluded.role_models, enabled = excluded.enabled, updated_by = excluded.updated_by,
           updated_at = excluded.updated_at`,
      )
      .bind(
        input.base_url,
        input.api_key,
        input.model,
        JSON.stringify(input.role_models),
        input.enabled ? 1 : 0,
        normalEmail(updatedBy),
        this.now(),
      )
      .run();
  }

  async deleteSharedLlm(): Promise<void> {
    await this.db.prepare(`DELETE FROM shared_llm WHERE id = 'lab'`).run();
  }
}
