import { getBaseUrl, type AssetOrder, type AssetResponseDto, type SearchFilter } from '@immich/sdk';

export type RaterMetric = {
  key: string;
  name: string;
  description: string;
  min: number;
  max: number;
  higherIsBetter: boolean;
};

export type RaterAssetScore = RaterMetric & { value: number };

export type RaterSearch = {
  filter: SearchFilter;
  scores: Array<{ metric: string; gte?: number; lte?: number }>;
  orderBy: Array<{ metric: string; direction: AssetOrder }>;
};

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
