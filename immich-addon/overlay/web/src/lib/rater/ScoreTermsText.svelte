<script lang="ts">
  import { getMetrics, type ScoreTerms } from '#lib/rater/api.ts';
  import { describeOrder, describeRange } from '#lib/rater/search.ts';

  let { scores = [], scoreOrder = [] }: ScoreTerms = $props();
</script>

{#await getMetrics() then metrics}
  {[
    ...scores.map((range) => describeRange(range, metrics)),
    ...scoreOrder.map((order) => describeOrder(order, metrics)),
  ].join(' · ')}
{/await}
