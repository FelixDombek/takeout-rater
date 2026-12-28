<script lang="ts">
  import { searchManager } from '#lib/managers/search-manager.svelte.ts';
  import ScoreFields from '#lib/rater/ScoreFields.svelte';
  import { getMetrics } from '#lib/rater/api.ts';
  import { LoadingSpinner, Text } from '@immich/ui';

  type Props = { onSearch: () => void };

  let { onSearch }: Props = $props();

  const search = $derived(searchManager.filter);
  const isSmart = $derived(Boolean(search.queryAssetId || (search.queryType === 'smart' && search.query)));

  // the text field is required, so Enter in a number field would complain about it instead of searching
  const onkeydown = (event: KeyboardEvent) => {
    if (event.key === 'Enter' && event.target instanceof HTMLInputElement && event.target.type === 'number') {
      event.preventDefault();
      onSearch();
    }
  };
</script>

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div data-testid="search-scores-section" {onkeydown}>
  {#await getMetrics()}
    <LoadingSpinner />
  {:then metrics}
    {#if metrics.length > 0}
      <ScoreFields
        {metrics}
        ranges={search.scores}
        orders={search.scoreOrder}
        defaultOrder={isSmart ? 'Best match first' : 'Newest first'}
      />
      {#if search.scoreOrder.length > 0}
        <Text size="small" color="muted">
          {isSmart ? 'Sorts the 500 best matches of your search. ' : ''}Photos without the first score are left out.
        </Text>
      {/if}
    {:else}
      <Text>No scores yet. In takeout-rater, use “Send scores to Immich” on the Scoring page.</Text>
    {/if}
  {:catch}
    <Text color="danger">Could not load the scores.</Text>
  {/await}
</div>
