import { getMetrics } from '#lib/rater/api.ts';
import { authenticate } from '#lib/utils/auth.ts';
import type { PageLoad } from './$types';

export const load = (async ({ url }) => {
  await authenticate(url);

  return {
    metrics: await getMetrics(),
    meta: {
      title: 'Ratings',
    },
  };
}) satisfies PageLoad;
