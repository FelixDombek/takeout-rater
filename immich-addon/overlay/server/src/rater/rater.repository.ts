import { Injectable } from '@nestjs/common';
import { sql, type Kysely, type RawBuilder, type SelectQueryBuilder } from 'kysely';
import { InjectKysely } from 'nestjs-kysely';
import { columns } from 'src/database.js';
import type { SearchFilter } from 'src/dtos/search.dto.js';
import { AssetOrder, VectorIndex } from 'src/enum.js';
import type { RaterMetricsDto, RaterScoresDto, RaterSearchDto } from 'src/rater/rater.dto.js';
import { probes } from 'src/repositories/database.repository.js';
import { SearchRepository } from 'src/repositories/search.repository.js';
import { DB } from 'src/schema/index.js';
import { anyUuid, searchAssetBuilder, searchAssetBuilderLegacy } from 'src/utils/database.js';
import { paginationHelper } from 'src/utils/pagination.js';

type Metric = RaterMetricsDto['metrics'][number];
type ScoreOptions = Pick<RaterSearchDto, 'scores' | 'orderBy'>;
type SearchOptions = ScoreOptions & { filter: SearchFilter };

/**
A text search gives every photo a rank instead of leaving some out, so sorting all of them by a score would lose the
text. This many of the best matches are sorted instead.
*/
const SORTED_MATCHES = 500;

/** Serialises creating the tables and adding metrics. Any number that Immich's own DatabaseLock does not use. */
const LOCK_ID = 7_201_986;

const metricColumns = sql`m.key, m.name, m.description, m.min, m.max, m.higher_is_better as "higherIsBetter"`;

/**
Scores live in their own schema. Immich's migrations and drift check only look at `public`, so an unmodified
Immich server runs on the same database and ignores them.
*/
@Injectable()
export class RaterRepository {
  private ready?: Promise<void>;

  constructor(@InjectKysely() private db: Kysely<DB>) {}

  async getMetrics(): Promise<Metric[]> {
    await this.ensureSchema();
    const { rows } = await sql<Metric>`select ${metricColumns} from takeout_rater.metric m order by m.id`.execute(
      this.db,
    );
    return rows;
  }

  /** Adds new metrics and updates the texts and ranges of known ones. */
  async upsertMetrics(metrics: Metric[]): Promise<void> {
    await this.ensureSchema();
    await this.db.transaction().execute(async (tx) => {
      await sql`select pg_advisory_xact_lock(${LOCK_ID})`.execute(tx);
      for (const { key, name, description, min, max, higherIsBetter } of metrics) {
        // not "on conflict": that would use up a smallint id each time an existing metric is sent again
        const { numAffectedRows } = await sql`
          update takeout_rater.metric
          set name = ${name}, description = ${description}, min = ${min}, max = ${max}, higher_is_better = ${higherIsBetter}
          where key = ${key}`.execute(tx);
        if (!numAffectedRows) {
          await sql`
            insert into takeout_rater.metric (key, name, description, min, max, higher_is_better)
            values (${key}, ${name}, ${description}, ${min}, ${max}, ${higherIsBetter})`.execute(tx);
        }
      }
    });
  }

  /** Stores scores for the user's own photos and returns how many of the checksums were found. */
  async upsertScores(userId: string, { metrics, assets }: RaterScoresDto): Promise<number> {
    await this.ensureSchema();
    const { rows } = await sql<{ matched: number }>`
      with input as materialized (
        select a.id as "assetId", i.values
        from jsonb_to_recordset(${JSON.stringify(assets)}::text::jsonb) as i(checksum text, values jsonb)
        inner join asset a on a.checksum = decode(i.checksum, 'hex') and a."ownerId" = ${userId}::uuid
      ), stored as (
        insert into takeout_rater.asset_score as s ("assetId", metric, value)
        select distinct on (input."assetId", m.id) input."assetId", m.id, v.value::real
        from input
        cross join lateral jsonb_array_elements_text(input.values) with ordinality as v(value, position)
        inner join jsonb_array_elements_text(${JSON.stringify(metrics)}::text::jsonb) with ordinality as k(key, position)
          on k.position = v.position
        inner join takeout_rater.metric m on m.key = k.key
        where v.value is not null
        on conflict ("assetId", metric) do update set value = excluded.value
        where s.value is distinct from excluded.value
      )
      select count(distinct "assetId")::int as matched from input`.execute(this.db);
    return rows[0].matched;
  }

  async getAssetScores(assetId: string): Promise<Array<Metric & { value: number }>> {
    await this.ensureSchema();
    const { rows } = await sql<Metric & { value: number }>`
      select ${metricColumns}, s.value
      from takeout_rater.asset_score s
      inner join takeout_rater.metric m on m.id = s.metric
      where s."assetId" = ${assetId}::uuid
      order by m.id`.execute(this.db);
    return rows;
  }

  async search(userId: string, options: SearchOptions, { size, offset }: { size: number; offset: number }) {
    const ids = await this.getMetricIds();
    let query = this.orderByScores(this.buildSearch(userId, options, ids).select(columns.searchAsset), options);
    if (options.orderBy.length === 0) {
      query = query.orderBy('asset.fileCreatedAt', 'desc');
    }
    return query
      .orderBy('asset.id')
      .limit(size + 1)
      .offset(offset)
      .execute();
  }

  /**
  Immich's search repository with the scores added to the two searches behind its search page. Going through this one,
  Immich's search service checks permissions and encodes the text as it always does.
  */
  async extendSearch(repository: SearchRepository, options: ScoreOptions): Promise<SearchRepository> {
    const ids = await this.getMetricIds();

    const searchMetadata: SearchRepository['searchMetadata'] = async (
      { page, size },
      { orderDirection = 'desc', ...search },
    ) => {
      const query = this.joinScores(
        searchAssetBuilderLegacy(this.db, search).select(columns.searchAsset),
        options,
        ids,
      );
      const items = await this.orderByScores(query, options)
        .orderBy('asset.fileCreatedAt', orderDirection)
        .orderBy('asset.id', orderDirection)
        .limit(size + 1)
        .offset((page - 1) * size)
        .execute();
      return paginationHelper(items, size);
    };

    const searchSmart: SearchRepository['searchSmart'] = ({ page, size }, search) =>
      this.db.transaction().execute(async (tx) => {
        await sql`set local vchordrq.probes = ${sql.lit(probes[VectorIndex.Clip])}`.execute(tx);
        const offset = (page - 1) * size;
        const matches = this.joinScores(searchAssetBuilderLegacy(tx, search), options, ids)
          .innerJoin('smart_search', 'asset.id', 'smart_search.assetId')
          .orderBy(sql`smart_search.embedding <=> ${search.embedding}`)
          .orderBy('asset.id');

        if (options.orderBy.length === 0) {
          const items = await matches
            .select(columns.searchAsset)
            .limit(size + 1)
            .offset(offset)
            .execute();
          return paginationHelper(items, size);
        }

        const best = await matches.clearSelect().select('asset.id').limit(SORTED_MATCHES).execute();
        const query = this.joinScores(searchAssetBuilderLegacy(tx, search).select(columns.searchAsset), options, ids);
        const items = await this.orderByScores(query, options)
          .where('asset.id', '=', anyUuid(best.map(({ id }) => id)))
          .orderBy('asset.id')
          .limit(size + 1)
          .offset(offset)
          .execute();
        return paginationHelper(items, size);
      });

    return Object.assign(Object.create(repository) as SearchRepository, { searchMetadata, searchSmart });
  }

  async count(userId: string, options: SearchOptions): Promise<number> {
    const ids = await this.getMetricIds();
    // later sort levels do not leave photos out, so they do not matter here
    const { total } = await this.buildSearch(userId, { ...options, orderBy: options.orderBy.slice(0, 1) }, ids)
      .select(sql<number>`count(*)::int`.as('total'))
      .executeTakeFirstOrThrow();
    return total;
  }

  private buildSearch(userId: string, { filter, ...options }: SearchOptions, ids: Map<string, number>) {
    const query = searchAssetBuilder(
      this.db,
      { filter },
      { userIds: [userId], lockedOwnerId: userId, viewingUserId: userId },
    );
    return this.joinScores(query, options, ids);
  }

  /** Keeps photos within the score ranges, and adds the scores that `orderByScores` needs. */
  private joinScores<T, O>(
    query: SelectQueryBuilder<DB, T & keyof DB, O>,
    { scores, orderBy }: ScoreOptions,
    ids: Map<string, number>,
  ) {
    // an unknown metric has no scores, so it matches nothing
    const isMetric = (alias: string, metric: string): RawBuilder<boolean> =>
      sql`${sql.ref(`${alias}.assetId`)} = asset.id and ${sql.ref(`${alias}.metric`)} = ${ids.get(metric) ?? -1}::smallint`;

    for (const [index, { metric }] of orderBy.entries()) {
      const alias = `order${index}`;
      const table = sql<{ value: number }>`takeout_rater.asset_score`.as(alias);
      const on = isMetric(alias, metric);
      // the cast drops the joined columns from the type, which are only used through sql.ref
      query = (index === 0
        ? query.innerJoin(table, (join) => join.on(on))
        : query.leftJoin(table, (join) => join.on(on))) as unknown as typeof query;
    }

    for (const { metric, gte, lte } of scores) {
      query = query.where(
        sql<boolean>`exists (
          select 1 from takeout_rater.asset_score s
          where ${isMetric('s', metric)}
            and s.value >= ${gte ?? -Infinity}::real and s.value <= ${lte ?? Infinity}::real
        )`,
      );
    }

    return query;
  }

  private orderByScores<T, O>(query: SelectQueryBuilder<DB, T & keyof DB, O>, { orderBy }: ScoreOptions) {
    for (const [index, { direction }] of orderBy.entries()) {
      const value = sql`${sql.ref(`order${index}.value`)}`;
      query = query.orderBy(value, (order) => {
        const ordered = direction === AssetOrder.Asc ? order.asc() : order.desc();
        // the first score is never null, and saying "nulls last" would keep postgres from using the index
        return index === 0 ? ordered : ordered.nullsLast();
      });
    }
    return query;
  }

  private async getMetricIds(): Promise<Map<string, number>> {
    await this.ensureSchema();
    const { rows } = await sql<{ id: number; key: string }>`select id, key from takeout_rater.metric`.execute(this.db);
    return new Map(rows.map(({ id, key }) => [key, id]));
  }

  /** Created on first use, because Immich runs its own migrations while the server starts. */
  private ensureSchema(): Promise<void> {
    this.ready ??= this.createSchema().catch((error) => {
      this.ready = undefined;
      throw error;
    });
    return this.ready;
  }

  private async createSchema(): Promise<void> {
    await this.db.transaction().execute(async (tx) => {
      await sql`select pg_advisory_xact_lock(${LOCK_ID})`.execute(tx);
      await sql`create schema if not exists takeout_rater`.execute(tx);
      await sql`
        create table if not exists takeout_rater.metric (
          id smallint generated always as identity primary key,
          key text not null unique,
          name text not null,
          description text not null default '',
          min real not null,
          max real not null,
          higher_is_better boolean not null
        )`.execute(tx);
      await sql`
        create table if not exists takeout_rater.asset_score (
          "assetId" uuid not null references public.asset (id) on update cascade on delete cascade,
          metric smallint not null references takeout_rater.metric (id) on delete cascade,
          value real not null,
          primary key ("assetId", metric)
        )`.execute(tx);
      await sql`
        create index if not exists asset_score_metric_value_idx
        on takeout_rater.asset_score (metric, value, "assetId")`.execute(tx);
    });
  }
}
