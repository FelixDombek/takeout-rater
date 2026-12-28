import { createZodDto } from 'nestjs-zod';
import z from 'zod';
import { AssetResponseSchema } from 'src/dtos/asset-response.dto.js';
import { MetadataSearchDto, SearchFilterSchema, SmartSearchDto, isNewShapeRequest } from 'src/dtos/search.dto.js';
import { AssetOrder, AssetOrderSchema } from 'src/enum.js';

const MetricKeySchema = z.string().min(1).max(200);

const RaterMetricSchema = z
  .object({
    key: MetricKeySchema.describe('Stable identifier: scorer:variant:metric'),
    name: z.string().min(1).max(200),
    description: z.string().max(2000).default(''),
    min: z.number(),
    max: z.number(),
    higherIsBetter: z.boolean(),
  })
  .meta({ id: 'RaterMetric' });

const RaterMetricsSchema = z.object({ metrics: z.array(RaterMetricSchema).max(500) }).meta({ id: 'RaterMetricsDto' });

const RaterScoresSchema = z
  .object({
    metrics: z.array(MetricKeySchema).min(1).max(500),
    assets: z
      .array(
        z.object({
          checksum: z
            .string()
            .regex(/^[\da-f]{40}$/)
            .describe('SHA-1 of the file contents, lower-case hex'),
          values: z.array(z.number().nullable()).describe('One value per metric, null to leave the stored value alone'),
        }),
      )
      .max(1000),
  })
  .refine(({ metrics, assets }) => assets.every(({ values }) => values.length === metrics.length), {
    message: 'Every asset needs one value per metric',
  })
  .meta({ id: 'RaterScoresDto' });

const RaterScoresResponseSchema = z
  .object({ matched: z.int().describe('Number of uploaded checksums that belong to one of your photos') })
  .meta({ id: 'RaterScoresResponseDto' });

const RaterAssetScoreSchema = RaterMetricSchema.extend({ value: z.number() }).meta({ id: 'RaterAssetScore' });

const RaterAssetScoresSchema = z.object({ scores: z.array(RaterAssetScoreSchema) }).meta({ id: 'RaterAssetScoresDto' });

const ScoreRangesSchema = z
  .array(z.object({ metric: MetricKeySchema, gte: z.number().optional(), lte: z.number().optional() }))
  .max(16)
  .default([]);

const ScoreOrdersSchema = z
  .array(z.object({ metric: MetricKeySchema, direction: AssetOrderSchema.default(AssetOrder.Desc) }))
  .max(4)
  .default([]);

const RaterSearchSchema = z
  .object({
    filter: SearchFilterSchema.optional(),
    scores: ScoreRangesSchema,
    orderBy: ScoreOrdersSchema.describe(
      'Photos without the first score are left out. Without an order, the newest photos come first',
    ),
    size: z.int().min(1).max(1000).default(250),
    offset: z.int().min(0).default(0),
  })
  .meta({ id: 'RaterSearchDto' });

/** The structured fields go to other methods of Immich's search repository, which know nothing about scores. */
const isFlat = (terms: object) => !isNewShapeRequest(terms);
const flatOnly = { message: 'filter, orderBy and cursor are not supported here' };

const RaterMetadataSearchSchema = z
  .object({
    terms: MetadataSearchDto.schema.refine(isFlat, flatOnly).describe('A request to /search/metadata'),
    scores: ScoreRangesSchema,
    orderBy: ScoreOrdersSchema.describe('Photos without the first score are left out'),
  })
  .meta({ id: 'RaterMetadataSearchDto' });

const RaterSmartSearchSchema = z
  .object({
    terms: SmartSearchDto.schema.refine(isFlat, flatOnly).describe('A request to /search/smart'),
    scores: ScoreRangesSchema,
    orderBy: ScoreOrdersSchema.describe(
      'Sorts the best matches of the text. Photos without the first score are left out',
    ),
  })
  .meta({ id: 'RaterSmartSearchDto' });

const RaterSearchResponseSchema = z
  .object({
    items: z.array(AssetResponseSchema),
    nextOffset: z.int().nullable(),
    total: z.int().nullable().describe('Number of matching photos, only on the first page'),
  })
  .meta({ id: 'RaterSearchResponseDto' });

export class RaterMetricsDto extends createZodDto(RaterMetricsSchema) {}
export class RaterScoresDto extends createZodDto(RaterScoresSchema) {}
export class RaterScoresResponseDto extends createZodDto(RaterScoresResponseSchema) {}
export class RaterAssetScoresDto extends createZodDto(RaterAssetScoresSchema) {}
export class RaterSearchDto extends createZodDto(RaterSearchSchema) {}
export class RaterSearchResponseDto extends createZodDto(RaterSearchResponseSchema) {}
export class RaterMetadataSearchDto extends createZodDto(RaterMetadataSearchSchema) {}
export class RaterSmartSearchDto extends createZodDto(RaterSmartSearchSchema) {}
