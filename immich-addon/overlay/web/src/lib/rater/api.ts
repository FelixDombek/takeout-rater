import {
  getBaseUrl,
  type AssetOrder,
  type AssetResponseDto,
  type MetadataSearchDto,
  type SearchFilter,
  type SearchResponseDto,
  type SmartSearchDto,
} from '@immich/sdk';

export type RaterMetric = {
  key: string;
  name: string;
  description: string;
  min: number;
  max: number;
  higherIsBetter: boolean;
};

export type RaterAssetScore = RaterMetric & { value: number };

export type RaterScoreRange = { metric: string; gte?: number; lte?: number };
export type RaterScoreOrder = { metric: string; direction: AssetOrder };

export type RaterSearch = { filter: SearchFilter; scores: RaterScoreRange[]; orderBy: RaterScoreOrder[] };

/** What the add-on puts next to Immich's own terms in the address of the search page. */
export type ScoreTerms = { scores?: RaterScoreRange[]; scoreOrder?: RaterScoreOrder[] };

export type RaterSearchResponse = { items: AssetResponseDto[]; nextOffset: number | null; total: number | null };

const request = async <T>(path: string, init?: RequestInit): Promise<T> => {
  const response = await fetch(`${getBaseUrl()}/rater${path}`, {
    ...init,
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => undefined)) as { message?: string } | undefined;
    throw new Error(body?.message ?? response.statusText);
  }
  return response.json() as Promise<T>;
};

export const getMetrics = async () => {
  const { metrics } = await request<{ metrics: RaterMetric[] }>('/metrics');
  return metrics;
};

export const getAssetScores = async (assetId: string, signal: AbortSignal) => {
  const { scores } = await request<{ scores: RaterAssetScore[] }>(`/assets/${assetId}`, { signal });
  return scores;
};

export const searchByScore = (search: RaterSearch, page: { offset: number; size: number }, signal: AbortSignal) =>
  request<RaterSearchResponse>('/search', { method: 'POST', body: JSON.stringify({ ...search, ...page }), signal });

export const hasScoreTerms = ({ scores, scoreOrder }: ScoreTerms) => Boolean(scores?.length || scoreOrder?.length);

/** Immich's search, with score ranges and sorting. */
const searchWithScores = (
  type: 'metadata' | 'smart',
  { scores, scoreOrder, ...terms }: (MetadataSearchDto | SmartSearchDto) & ScoreTerms,
) =>
  request<SearchResponseDto>(`/search/${type}`, {
    method: 'POST',
    body: JSON.stringify({ terms, scores, orderBy: scoreOrder }),
  });

export const searchAssetsWithScores = (terms: MetadataSearchDto & ScoreTerms) => searchWithScores('metadata', terms);
export const searchSmartWithScores = (terms: SmartSearchDto & ScoreTerms) => searchWithScores('smart', terms);
