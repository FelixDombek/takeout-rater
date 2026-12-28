import { MediaType } from '#lib/constants.ts';
import type { RaterMetric, RaterScoreOrder, RaterScoreRange, RaterSearch, ScoreTerms } from '#lib/rater/api.ts';
import type { SearchFilter as SearchForm } from '#lib/types.ts';
import { asLocalTimeISO } from '#lib/utils/date-time.ts';
import { AssetOrder, AssetTypeEnum, AssetVisibility, type SearchFilter } from '@immich/sdk';
import type { DateTime } from 'luxon';

export type ScoreRange = { metric?: string; gte?: number; lte?: number };
export type ScoreOrder = { metric?: string; direction: AssetOrder };

/** What the Ratings page adds to Immich's own search form. */
export type RatingsForm = {
  ranges: ScoreRange[];
  orders: ScoreOrder[];
  albumId?: string;
  fileName: string;
};

export const MAX_RANGES = 8;
export const MAX_ORDERS = 4;

const STORAGE_KEY = 'rater-ratings-form';

export const bestFirst = (metric?: RaterMetric) =>
  metric?.higherIsBetter === false ? AssetOrder.Asc : AssetOrder.Desc;

/** The form as it was left in this tab, without scores that no longer exist. */
export const loadForm = (metrics: RaterMetric[]): RatingsForm => {
  const known = new Set(metrics.map(({ key }) => key));
  const isKnown = ({ metric }: { metric?: string }) => metric !== undefined && known.has(metric);
  try {
    const stored = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? 'null') as RatingsForm | null;
    if (stored) {
      return {
        ...stored,
        ranges: stored.ranges.filter((range) => isKnown(range)),
        orders: stored.orders.filter((order) => isKnown(order)),
      };
    }
  } catch {
    // unreadable: start over
  }
  return emptyForm(metrics);
};

export const emptyForm = (metrics: RaterMetric[]): RatingsForm => {
  const metric = metrics.find(({ key }) => key.startsWith('aesthetic')) ?? metrics.at(0);
  return {
    ranges: [],
    orders: metric ? [{ metric: metric.key, direction: bestFirst(metric) }] : [],
    fileName: '',
  };
};

export const saveForm = (form: RatingsForm) => sessionStorage.setItem(STORAGE_KEY, JSON.stringify(form));

/** In Immich's form, '' stands for "unknown" and undefined for "any". */
const equals = (value: string | undefined) => (value === undefined ? undefined : { eq: value === '' ? null : value });

const escapeLike = (text: string) => text.replaceAll(/[\\%_]/g, String.raw`\$&`);

const toFilter = (search: SearchForm, { albumId, fileName }: RatingsForm): SearchFilter => {
  const { takenAfter, takenBefore } = search.date;
  return {
    visibility: { eq: search.display.isArchive ? AssetVisibility.Archive : AssetVisibility.Timeline },
    isFavorite: search.display.isFavorite ? { eq: true } : undefined,
    hasAlbums: search.display.isNotInAlbum ? { eq: false } : undefined,
    type:
      search.mediaType === MediaType.All
        ? undefined
        : { eq: search.mediaType === MediaType.Image ? AssetTypeEnum.Image : AssetTypeEnum.Video },
    personIds: search.personIds.size > 0 ? { all: [...search.personIds] } : undefined,
    tagIds: search.tagIds?.size ? { all: [...search.tagIds] } : undefined,
    hasTags: search.tagIds === null ? { eq: false } : undefined,
    albumIds: albumId ? { any: [albumId] } : undefined,
    country: equals(search.location.country),
    state: equals(search.location.state),
    city: equals(search.location.city),
    make: equals(search.camera.make),
    model: equals(search.camera.model),
    lensModel: equals(search.camera.lensModel),
    rating: search.rating === undefined ? undefined : { eq: search.rating },
    originalFileName: fileName.trim() ? { like: escapeLike(fileName.trim()) } : undefined,
    takenAt:
      takenAfter || takenBefore
        ? {
            gte: takenAfter && asLocalTimeISO(takenAfter.startOf('day') as DateTime<true>),
            lte: takenBefore && asLocalTimeISO(takenBefore.endOf('day') as DateTime<true>),
          }
        : undefined,
  };
};

export const toSearch = (search: SearchForm, form: RatingsForm): RaterSearch => ({
  filter: toFilter(search, form),
  scores: withMetric(form.ranges),
  orderBy: withMetric(form.orders),
});

const withMetric = <T extends { metric?: string }>(items: T[]) =>
  items.filter((item): item is T & { metric: string } => Boolean(item.metric));

/** The part of the search page's address for the scores chosen in the search bar. */
export const toScoreTerms = ({ scores, scoreOrder }: Pick<SearchForm, 'scores' | 'scoreOrder'>): ScoreTerms => {
  const ranges = withMetric(scores).filter(({ gte, lte }) => gte !== undefined || lte !== undefined);
  const orders = withMetric(scoreOrder);
  return {
    scores: ranges.length > 0 ? ranges : undefined,
    scoreOrder: orders.length > 0 ? orders : undefined,
  };
};

export const getScoresTitle = (search: Pick<SearchForm, 'scores' | 'scoreOrder'>) => {
  const { scores = [], scoreOrder = [] } = toScoreTerms(search);
  const count = scores.length + scoreOrder.length;
  return count > 0 ? `Scores (${count})` : undefined;
};

export const describeRange = ({ metric, gte, lte }: RaterScoreRange, metrics: RaterMetric[]) => {
  const name = metrics.find(({ key }) => key === metric)?.name ?? metric;
  if (gte !== undefined && lte !== undefined) {
    return `${name} ${gte} to ${lte}`;
  }
  return gte === undefined ? `${name} up to ${lte}` : `${name} from ${gte}`;
};

export const describeOrder = ({ metric, direction }: RaterScoreOrder, metrics: RaterMetric[]) => {
  const name = metrics.find(({ key }) => key === metric)?.name ?? metric;
  return `${name}, ${direction === AssetOrder.Asc ? 'lowest' : 'highest'} first`;
};

/** Enough digits to tell scores apart: 0.734 on a 0 to 1 scale, 52.3 on a 0 to 100 one. */
export const formatScore = (value: number, { min, max }: RaterMetric) => {
  const range = Math.abs(max - min) || 1;
  const digits = Math.min(4, Math.max(0, 3 - Math.ceil(Math.log10(range))));
  return value.toFixed(digits);
};
